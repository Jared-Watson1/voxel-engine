//! The way through a ship on foot: the shortest over a grid on its floor.

use std::collections::{HashMap, VecDeque};

use glam::{DVec3, IVec2};

const CELL_M: f64 = 0.125;
/// Around a walker's axis; the body's radius and a little more.
const CLEAR_M: f64 = 0.44;
/// Heights over the floor at which the way has to be clear: the thighs, the chest and the head.
const HEIGHTS_M: [f64; 3] = [0.5, 0.9, 1.3];
/// Cells looked at before a place counts as out of reach.
const MOST_CELLS: usize = 40_000;

fn point(cell: IVec2, floor_m: f64) -> DVec3 {
    DVec3::new(
        f64::from(cell.x) * CELL_M,
        floor_m,
        f64::from(cell.y) * CELL_M,
    )
}

/// Points on the floor from `from` to the nearest place within `near_m` of `to`, both in ship
/// space, with the last one reached last. `air` is the distance to everything solid. `None`
/// without a way.
pub fn find(
    from: DVec3,
    to: DVec3,
    near_m: f64,
    floor_m: f64,
    air: impl Fn(DVec3) -> f64,
) -> Option<Vec<DVec3>> {
    let cell = |p: DVec3| {
        (DVec3::new(p.x, p.z, 0.0) / CELL_M)
            .round()
            .truncate()
            .as_ivec2()
    };
    let clear = |c: IVec2| {
        let p = point(c, floor_m);
        let floor = air(p + DVec3::Y * 0.1) < 0.2;
        floor && HEIGHTS_M.iter().all(|h| air(p + DVec3::Y * *h) >= CLEAR_M)
    };
    // The walker may stand closer to a wall than a way may lead: from the nearest clear cell.
    let own = cell(from);
    let start = (-4..=4)
        .flat_map(|x| (-4..=4).map(move |y| own + IVec2::new(x, y)))
        .filter(|c| clear(*c))
        .min_by_key(|c| (*c - own).length_squared())?;
    let there = |c: IVec2| point(c, floor_m).distance(to.with_y(floor_m)) <= near_m;
    let mut before = HashMap::from([(start, start)]);
    let mut open = VecDeque::from([start]);
    while let Some(c) = open.pop_front() {
        if there(c) {
            let mut way = vec![point(c, floor_m)];
            let mut c = c;
            while before[&c] != c {
                c = before[&c];
                way.push(point(c, floor_m));
            }
            way.reverse();
            return Some(way);
        }
        if before.len() > MOST_CELLS {
            return None;
        }
        // Straight steps first: with equal lengths the way keeps its direction.
        for step in [IVec2::X, IVec2::NEG_X, IVec2::Y, IVec2::NEG_Y] {
            let next = c + step;
            if !before.contains_key(&next) && clear(next) {
                before.insert(next, c);
                open.push_back(next);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A floor of 6 x 4 m with a wall across it that has a way of 1.1 m at one end.
    fn air(p: DVec3) -> f64 {
        let floor = p.y;
        let sides = (3.0 - p.x.abs()).min(2.0 - p.z.abs());
        let to_wall = DVec3::new((p.x.abs() - 0.1).max(0.0), 0.0, (p.z - 0.9).max(0.0));
        floor.min(sides).min(to_wall.length())
    }

    #[test]
    fn the_way_leads_round_a_wall_and_not_through_a_shut_one() {
        let (from, to) = (DVec3::new(-2.0, 0.0, -1.0), DVec3::new(2.0, 0.0, -1.0));
        let way = find(from, to, 0.3, 0.0, air).unwrap();
        assert!(way.last().unwrap().distance(to) <= 0.3);
        assert!(way.iter().all(|p| air(*p + DVec3::Y * 0.9) >= CLEAR_M));
        assert!(way.windows(2).all(|w| w[0].distance(w[1]) < CELL_M * 1.01));
        assert!(way.iter().any(|p| p.z > 1.3));
        let shut = |p: DVec3| air(p).min(p.x.abs());
        assert!(find(from, to, 0.3, 0.0, shut).is_none());
    }
}
