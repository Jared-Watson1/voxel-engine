//! The view into a room: from where the longest way through its air begins.

use glam::DVec3;

use super::model::ShipModel;
use super::site::EYE_M;

/// Between the places tried.
const STEP_M: f64 = 0.5;
/// Air around the eye, and between it and a ceiling.
const AIR_M: f64 = 0.25;

/// Room of the hull's cell at `p`, `None` in a wall and outside.
fn room_at(model: &ShipModel, p: DVec3) -> Option<usize> {
    let hull = &model.hull;
    let cell = ((p - hull.at_m) / hull.voxel_m).floor();
    let size = hull.grid.size;
    if cell.min_element() < 0.0 || (size.as_dvec3() - cell).min_element() < 1.0 {
        return None;
    }
    let c = cell.as_uvec3();
    let i = c.x + size.x * (c.y + size.y * c.z);
    usize::from(*hull.room.get(i as usize)?).checked_sub(1)
}

/// The eye and its direction in ship space. `air` is the signed distance to everything solid.
/// `None` for a room nobody can stand in.
pub fn view(model: &ShipModel, room: usize, air: impl Fn(DVec3) -> f64) -> Option<(DVec3, DVec3)> {
    let space = model.rooms.get(room)?;
    let inside = |p: DVec3| room_at(model, p) == Some(room);
    let size = space.max_m - space.min_m;
    let mut best: Option<(f64, DVec3, DVec3)> = None;
    for k in 0..(size.z / STEP_M).ceil() as u32 {
        for i in 0..(size.x / STEP_M).ceil() as u32 {
            let along = DVec3::new(f64::from(i) + 0.5, 0.0, f64::from(k) + 0.5) * STEP_M;
            let Some(eye) = eye_over(model, space.min_m + along, size.y, &inside) else {
                continue;
            };
            if !inside(eye) || air(eye) < AIR_M {
                continue;
            }
            for turn in 0..16 {
                let a = f64::from(turn) * std::f64::consts::TAU / 16.0;
                // A little down: the floor and what stands on it.
                let way = DVec3::new(a.cos(), -0.15, a.sin()).normalize();
                let mut far = 0.0;
                while far < 60.0 && inside(eye + way * far) {
                    let d = air(eye + way * far);
                    if d < 0.02 {
                        break;
                    }
                    far += d.min(0.25);
                }
                if best.is_none_or(|(most, ..)| far > most) {
                    best = Some((far, eye, way));
                }
            }
        }
    }
    best.map(|(_, eye, way)| (eye, way))
}

/// The eye of somebody who stands on the lowest floor over `foot` with room to stand.
fn eye_over(
    model: &ShipModel,
    foot: DVec3,
    height_m: f64,
    inside: &impl Fn(DVec3) -> bool,
) -> Option<DVec3> {
    let step = model.hull.voxel_m;
    let mut floor = None;
    for j in 0..(height_m / step).ceil() as u32 {
        let y = f64::from(j) * step;
        if !inside(foot + DVec3::Y * (y + 0.5 * step)) {
            floor = None;
            continue;
        }
        let floor = *floor.get_or_insert(y);
        if y + step - floor >= EYE_M + AIR_M {
            return Some(foot + DVec3::Y * (floor + EYE_M));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// The assets as they are drawn: the eye is in the room, off the walls, and sees some of it.
    #[test]
    fn the_eye_stands_in_the_room() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for asset in [
            "assets/models/hauler",
            "assets/models/shuttle",
            "assets/models/mothership",
        ] {
            let model = crate::ship::load(&root.join(asset)).unwrap();
            let built = crate::ship::build::build(&model, 4).unwrap();
            for (i, room) in model.rooms.iter().enumerate() {
                let (eye, way) = view(&model, i, |p| built.field.distance_m(p)).unwrap();
                assert_eq!(room_at(&model, eye), Some(i), "{asset} {}", room.name);
                assert!(built.field.distance_m(eye) >= AIR_M);
                let ahead = room_at(&model, eye + way);
                assert_eq!(ahead, Some(i), "{asset} {}: {eye} {way}", room.name);
                println!("{asset} {}: from {eye:.1} along {way:.1}", room.name);
            }
        }
    }
}
