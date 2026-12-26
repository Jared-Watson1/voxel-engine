use std::path::PathBuf;

use super::*;
use crate::ship::build::build;

fn repo(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

fn box_dir() -> PathBuf {
    repo("tools/test_asset/box")
}

/// The test drawing with a sheet of these lines.
fn with_sheet(text: &str) -> Result<ShipModel, String> {
    let art = art::read(&box_dir().join("art.vxm")).unwrap();
    assemble("box".into(), art, sheet::parse(text)?, text)
}

fn near(a: DVec3, b: [f64; 3]) {
    assert!(a.distance(b.into()) < 1e-9, "{a} is not {b:?}");
}

/// Room code of a cell in the drawing's cells.
fn room_at(model: &ShipModel, x: usize, y: usize, z: usize) -> u8 {
    model.hull.room[x + 9 * (y + 6 * z)]
}

#[test]
fn a_sheet_gives_names_their_places() {
    let model = load(&box_dir()).unwrap();
    assert_eq!(model.name, "test box");
    near(model.hull.at_m, [-0.5625, -0.125, 0.0]);

    let names: Vec<&str> = model.rooms.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, ["fore", "aft"]);
    // Cells -3 to 2 of the drawing, whose origin lies half a cell into cell 0.
    near(model.rooms[0].min_m, [-0.4375, 0.0, 0.125]);
    near(model.rooms[0].max_m, [0.3125, 0.5, 0.625]);
    assert_eq!(room_at(&model, 3, 2, 4), 1);
    assert_eq!(room_at(&model, 3, 2, 5), 2);
    assert_eq!(room_at(&model, 0, 0, 0), 0);

    // The doorway: the room's side of it is the room's, the outer layer is outside.
    assert_eq!(room_at(&model, 7, 2, 2), 1);
    assert_eq!(room_at(&model, 8, 2, 2), 0);
    let door = &model.doors[0];
    near(door.way.centre_m, [0.4375, 0.1875, 0.375]);
    near(door.way.half_m, [0.125, 0.1875, 0.125]);
    assert_eq!((door.out, door.open_s), (DVec3::X, 1.5));
    let ramp = door.ramp.unwrap();
    assert_eq!(ramp.piece, 1);
    near(ramp.top_m, [0.5625, 0.0, 0.375]);

    let crate_ = &model.parts[0];
    // Drawn at (2, 1, 6), moved by one cell.
    near(crate_.at_m, [-0.1875, 0.0, 0.75]);
    assert_eq!(
        (crate_.room, crate_.piece, crate_.solid),
        (Some(1), 0, true)
    );
    let rough = |rgb: [u8; 3]| {
        let paints = &crate_.grid.paints;
        paints.iter().find(|p| p.rgb == rgb).unwrap().kind
    };
    assert_eq!(
        rough([0x7a, 0x5c, 0x33]),
        PaintKind::Solid { roughness: 0.9 }
    );
    assert_eq!(
        rough([0xd0, 0x8a, 0x2e]),
        PaintKind::Solid { roughness: 0.7 }
    );

    let leaf = &model.parts[1];
    assert_eq!((leaf.piece, leaf.solid), (1, false));
    let piece = &model.pieces[1];
    let drives: Vec<Drive> = piece.motions.iter().map(|m| m.0).collect();
    use Drive::{Door, Game, LegPressed, LegStowed, Swing};
    assert_eq!(
        drives,
        [Door(0), LegStowed(0), LegPressed(0), Swing(0), Game(3)]
    );
    let Motion::Turn { to_rad, axis, .. } = piece.motions[1].1 else {
        panic!("{:?}", piece.motions[1]);
    };
    assert!((to_rad - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    assert_eq!(axis, DVec3::Y);
    assert_eq!(piece.blocks.len(), 1);

    assert_eq!((model.lamps.len(), model.low_lamps.len()), (2, 1));
    // Drawn at (3.5, 4.5, 5) with a reach of 8 cells.
    near(model.lamps[0].at_m, [-0.125, 0.4375, 0.625]);
    assert_eq!(model.lamps[0].reach_m, 1.0);
    assert_eq!(model.seats[0].facing, DVec3::NEG_Z);
    let spots: Vec<SpotKind> = model.spots.iter().map(|s| s.what).collect();
    assert_eq!(
        spots,
        [SpotKind::Door(0), SpotKind::Seat(0), SpotKind::Game(7)]
    );
    near(model.screens[0].corners_m[0], [-0.3125, 0.125, 0.1375]);
    near(model.screens[1].corners_m[2], [0.1, 0.1, 0.2]);
    assert_eq!((model.screens[0].room, model.screens[1].room), (0, 1));
    near(model.slots[0].at_m, [0.0, 0.625, 0.625]);

    let p = &model.physics;
    assert_eq!(
        (p.dry_mass_kg, p.hull.len(), p.floats.len()),
        (1000.0, 1, 1)
    );
    assert_eq!(p.thrusters[0].direction, DVec3::Y);
    assert!((p.thrusters[0].swing.unwrap().rate_rad_s.to_degrees() - 45.0).abs() < 1e-9);
    near(p.legs[0].hip_m, [0.0, -0.125, 0.625]);
    build(&model, 2).unwrap();
}

#[test]
fn without_a_sheet_everything_stands_and_is_lit() {
    let model = load_drawing(&box_dir()).unwrap();
    assert_eq!(model.name, "box");
    assert_eq!((model.rooms.len(), model.pieces.len()), (1, 1));
    assert_eq!(model.rooms[0].name, "inside");
    near(model.rooms[0].min_m, [-0.4375, 0.0, 0.125]);
    near(model.rooms[0].max_m, [0.3125, 0.5, 1.125]);
    assert_eq!(model.parts[0].room, Some(0));
    assert!(model.parts.iter().all(|p| p.solid && p.piece == 0));
    assert_eq!((model.lamps.len(), model.low_lamps.len()), (1, 1));
    build(&model, 2).unwrap();
}

/// The assets that ship: no sheet is needed to load, stand and be lit.
#[test]
fn the_drawings_in_the_repo_load_and_build() {
    for name in ["shuttle", "fuel-pump"] {
        let dir = repo("assets/models").join(name);
        let model = load(&dir).unwrap();
        assert_eq!(model.name, name);
        assert!(model.physics.dry_mass_kg > 0.0 && !model.physics.hull.is_empty());
        let built = build(&model, 4).unwrap();
        let light = &built.mesh.light;
        assert!(light.lamps.iter().any(|&t| t != 0), "{name} is dark");
    }
}

#[test]
fn a_wrong_name_tells_its_line_and_what_there_is() {
    let error = with_sheet(
        "(\n  pieces: [\n    (name: \"lid\", parts: [\"dor\"]),\n  ],\n  \
         spots: [(target: (m: (0, 0, 0, 1, 1, 1)), what: Seat(\"captain\"), reach_m: 2)],\n)",
    )
    .unwrap_err();
    // Both mistakes at once.
    assert!(error.contains("line 3: piece \"lid\""), "{error}");
    assert!(error.contains("There are: crate, door"), "{error}");
    assert!(
        error.contains("line 5: spots: there is no seat \"captain\""),
        "{error}"
    );
}

#[test]
fn mistakes_in_a_sheet_are_errors() {
    for (text, word) in [
        ("(\n  romes: [],\n)", "line 2"),
        (
            "(rooms: [(name: \"a\", space: (cells: (0, 0, 0)))])",
            "line 1",
        ),
        (
            "(slots: [(name: \"a\", at: (cells: (0, 0, 0)))])",
            "use vox",
        ),
        ("(slots: [(name: \"a\", at: (feet: (0, 0, 0)))])", "feet"),
        (
            "(rooms: [(name: \"a\", space: (cells: (50, 0, 0, 60, 1, 1)))])",
            "no empty cell",
        ),
        (
            "(rooms: [(name: \"a\", space: (cells: (-3, 0, 1, 2, 3, 8))), \
             (name: \"a\", space: (cells: (-3, 0, 1, 2, 3, 8)))])",
            "two of the rooms",
        ),
        (
            "(paints: [(colour: \"#123456\", glow: 1)])",
            "nothing in the drawing",
        ),
        ("(paints: [(colour: \"#808080\")])", "one of roughness"),
        ("(paints: [(colour: \"grey\", glow: 1)])", "not a colour"),
        ("(parts: [(name: \"crate\", room: \"attic\")])", "attic"),
        (
            "(pieces: [(name: \"a\", parts: [\"door\"]), (name: \"b\", parts: [\"leaf\"])])",
            "belongs to piece \"a\"",
        ),
        (
            "(screens: [(uv: (0, 0, 1, 1), room: \"inside\")])",
            "corners",
        ),
        (
            "(screens: [(drawn: \"dail\", uv: (0, 0, 1, 1), room: \"inside\")])",
            "There are: dial",
        ),
    ] {
        let error = with_sheet(text).unwrap_err();
        assert!(error.contains(word), "{text} gives: {error}");
    }
}

#[test]
fn a_broken_sheet_names_its_file() {
    let dir = std::env::temp_dir().join(format!("vx-asset-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(box_dir().join("art.vxm"), dir.join("art.vxm")).unwrap();
    std::fs::write(dir.join("sheet.ron"), "(\n\n  name: 5,\n)").unwrap();
    let error = load(&dir).map(|_| ()).unwrap_err().to_string();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(error.contains("sheet.ron: line 3"), "{error}");
}

#[test]
fn stars_stand_for_any_letters() {
    for (pattern, name, yes) in [
        ("pad0*", "pad0s", true),
        ("pad*s", "pad0s", true),
        ("*", "", true),
        ("pad*f", "pad0s", false),
        ("pad", "pad0s", false),
        ("*a*b", "xaab", true),
    ] {
        assert_eq!(matches(pattern, name), yes, "{pattern} {name}");
    }
}
