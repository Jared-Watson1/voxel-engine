use std::path::Path;

use super::*;
use crate::ship::testship::test_ship;
use crate::ship::{load, load_drawing};

fn dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/test_asset/box")
}

fn warned(model: &ShipModel) -> Vec<String> {
    inspect(model, 2).unwrap().warnings
}

#[test]
fn a_sound_ship_has_no_warning() {
    assert_eq!(warned(&load(&dir()).unwrap()), [""; 0]);
    assert_eq!(warned(&test_ship()), [""; 0]);
}

#[test]
fn the_table_counts_what_is_built() {
    let model = load(&dir()).unwrap();
    let report = inspect(&model, 2).unwrap();
    let mesh = build(&model, 2).unwrap().mesh;
    assert_eq!(report.bytes, mesh.bytes());
    assert_eq!(report.light_map, Some(mesh.light.size));
    // A crate in two colours: a top, a bottom and two faces on each side.
    let cost = report.costs.iter().find(|c| c.name == "crate").unwrap();
    assert_eq!(cost.faces, 10);
    assert!(report.costs.is_sorted_by(|a, b| a.faces >= b.faces));
    // The hull is 9 by 6 by 10 cells and the crate and the leaf lie within.
    assert_eq!(report.size_m, DVec3::new(1.125, 0.75, 1.25));
}

#[test]
fn a_hole_in_a_room_is_told_with_its_place() {
    let mut model = load_drawing(&dir()).unwrap();
    // The leaf stands in the doorway and closes it.
    assert_eq!(warned(&model), [""; 0]);
    model.parts.remove(1);
    let [warning] = warned(&model).try_into().unwrap();
    // The first room cells behind the way: x 2, y 0 to 2, z 2 to 3 of the drawing.
    assert!(
        warning.contains("\"inside\" is open to the outside"),
        "{warning}"
    );
    assert!(warning.contains("around (2, 2, 3)"), "{warning}");
    assert!(warning.contains("6 cell(s)"), "{warning}");
}

#[test]
fn a_doorway_in_the_wrong_place_is_told() {
    let sound = load(&dir()).unwrap();
    // Within the room.
    let mut model = sound.clone();
    model.doors[0].way.centre_m.x -= 0.25;
    let warnings = warned(&model);
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("does not lead from a room")),
        "{warnings:?}"
    );
    // In the wall beside the hole.
    let mut model = sound.clone();
    model.doors[0].way.centre_m.z += 0.125;
    let warnings = warned(&model);
    assert!(
        warnings.iter().any(|w| w.contains("6 cells of hull in it")),
        "{warnings:?}"
    );
    // One side only.
    for (code, side) in [(0, "wholly outside"), (1, "wholly inside")] {
        let mut model = sound.clone();
        for z in 2..4 {
            for y in 1..4 {
                for x in 7..9 {
                    model.hull.room[x + 9 * (y + 6 * z)] = code;
                }
            }
        }
        let warnings = warned(&model);
        assert!(warnings.iter().any(|w| w.contains(side)), "{warnings:?}");
    }
}

#[test]
fn a_part_in_a_wall_is_told() {
    let mut model = load(&dir()).unwrap();
    // Half of the crate into the deck.
    model.parts[0].at_m.y -= 0.0625;
    let [warning] = warned(&model).try_into().unwrap();
    assert!(
        warning.starts_with("50 % of the part \"crate\""),
        "{warning}"
    );
}

#[test]
fn speckle_and_a_full_light_map_are_told() {
    let mut model = load(&dir()).unwrap();
    let paint = model.parts[0].grid.paints[0];
    let other = crate::ship::model::Paint {
        rgb: [1, 2, 3],
        ..paint
    };
    let part = &mut model.parts[0];
    part.voxel_m = 0.125 / 80.0;
    part.grid = crate::ship::model::PartGrid {
        size: glam::UVec3::splat(80),
        paints: vec![paint, other],
        cells: (0..80 * 80 * 80)
            .map(|i| ((i + i / 80 + i / 6400) % 2) as u8 + 1)
            .collect(),
    };
    let report = inspect(&model, 2).unwrap();
    let [warning] = report.warnings.clone().try_into().unwrap();
    assert!(
        warning.contains("more than 30000") && warning.contains("crate (38400)"),
        "{warning}"
    );

    // Sixteen of them in the hull's voxels: the engine cannot hold their light.
    model.parts[0].voxel_m = 0.125;
    model.parts = vec![model.parts[0].clone(); 16];
    let report = inspect(&model, 2).unwrap();
    assert_eq!(report.light_map, None);
    assert!(report.faces() > 0);
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("light map is full"))
    );
}
