//! What is under the hull: the ground beneath its bow, tail and sides, which a ship that sinks
//! beside an edge would come down on before its feet reach theirs.

use glam::{DVec2, DVec3};

use crate::ShipDesc;
use crate::lookout::{Look, Senses, View, level};

/// Greatest distance between two points looked from along the edge of a box.
const APART_M: f64 = 5.0;
/// Points nearer to each other than this count as one, the lower.
const SAME_M: f64 = 0.5;
/// Points measured in a step. The others keep what was found under them a few steps before.
const RAYS: usize = 4;
/// As far down as it takes a ship to stop its greatest sink in comfort.
const SIGHT_M: f64 = 150.0;
/// Ground found under a point holds until the point is this far from there.
const HOLDS_WITHIN_M: f64 = 1.5;

#[derive(Debug, Clone)]
struct Point {
    /// On the underside, in ship space.
    from_m: DVec3,
    /// Height of the box over it, from which the ray starts.
    tall_m: f64,
    found: Option<Look>,
}

/// The points of the underside and the ground last seen under each.
#[derive(Debug, Clone, Default)]
pub(crate) struct Underside {
    points: Vec<Point>,
    next: usize,
}

impl Underside {
    pub fn new(desc: &ShipDesc) -> Self {
        let mut points: Vec<Point> = Vec::new();
        for b in desc.hull.iter().chain(&desc.floats) {
            let along = |half_m: f64| (2.0 * half_m / APART_M).ceil().clamp(1.0, 8.0) as i32;
            let (nx, nz) = (along(b.half_m.x), along(b.half_m.z));
            for (i, k) in (0..=nx).flat_map(|i| (0..=nz).map(move |k| (i, k))) {
                if i != 0 && i != nx && k != 0 && k != nz {
                    continue;
                }
                let share = |i: i32, n: i32| 2.0 * f64::from(i) / f64::from(n) - 1.0;
                let from_m = b.centre_m + b.half_m * DVec3::new(share(i, nx), -1.0, share(k, nz));
                let near = |p: &&mut Point| {
                    let off = p.from_m - from_m;
                    DVec2::new(off.x, off.z).length() < SAME_M
                };
                let point = Point {
                    from_m,
                    tall_m: 2.0 * b.half_m.y,
                    found: None,
                };
                match points.iter_mut().find(near) {
                    Some(same) if same.from_m.y > from_m.y => *same = point,
                    Some(_) => {}
                    None => points.push(point),
                }
            }
        }
        Self { points, next: 0 }
    }

    /// Forgets the ground, for a ship that does not sink.
    pub fn rest(&mut self) {
        for point in &mut self.points {
            point.found = None;
        }
    }

    /// The least height of the underside over the ground, endless where none is known. With `asks`
    /// the surroundings tell the height under one point where no ray meets the ground.
    pub fn height_m(&mut self, senses: &Senses, view: &View, asks: bool) -> f64 {
        let (pose, up) = (&senses.state.pose, view.up);
        let count = self.points.len();
        for i in 0..RAYS.min(count) {
            let point = &mut self.points[(self.next + i) % count];
            let at_m = pose.point_out(point.from_m);
            let start_m = at_m + up * (point.tall_m * pose.dir_out(DVec3::Y).dot(up).max(0.0));
            let hit = senses.ground.cast(start_m, -up, SIGHT_M);
            let clear_m = match hit {
                Some(hit) => hit.distance_m - (start_m - at_m).dot(up),
                None if asks && i == 0 => senses.around.above_ground_m(at_m),
                None => continue,
            };
            point.found = Some(Look { at_m, clear_m });
        }
        self.next = (self.next + RAYS) % count.max(1);
        let mut least = f64::INFINITY;
        for point in &self.points {
            let Some(look) = point.found else { continue };
            let off = pose.point_out(point.from_m) - look.at_m;
            if level(off, up).length() < HOLDS_WITHIN_M {
                least = least.min(look.clear_m + off.dot(up));
            }
        }
        least
    }
}
