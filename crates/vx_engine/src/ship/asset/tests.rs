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
    let [dock] = model.docks[..] else {
        panic!("{:?}", model.docks);
    };
    assert_eq!((dock.door, dock.outward, dock.up), (0, DVec3::X, DVec3::Y));
    near(dock.centre_m, [0.5625, 0.0, 0.375]);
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
    let pieces: Vec<&str> = model.pieces.iter().map(|p| p.name.as_str()).collect();
    assert_eq!((model.rooms.len(), pieces), (1, vec!["ship", "lean"]));
    assert_eq!(model.rooms[0].name, "inside");
    near(model.rooms[0].min_m, [-0.4375, 0.0, 0.125]);
    near(model.rooms[0].max_m, [0.3125, 0.5, 1.125]);
    assert_eq!(model.parts[0].room, Some(0));
    assert!(model.docks.is_empty());
    let placed: Vec<_> = model.parts.iter().map(|p| (p.solid, p.piece)).collect();
    assert_eq!(placed, [(true, 0), (true, 0), (true, 1)]);
    assert_eq!((model.lamps.len(), model.low_lamps.len()), (1, 1));
    build(&model, 2).unwrap();
}

/// The panel of 4 x 2 x 1 voxels of 1/16 m that `box.js` leans by 35 and turns by 30 degrees.
#[test]
fn a_turned_part_keeps_its_corners_normals_and_screens() {
    let sheet = "(screens: [(drawn: \"dial\", uv: (0, 0, 0.5, 1), room: \"inside\"), \
                 (drawn: \"gauge\", uv: (0.5, 0, 1, 1), room: \"inside\")])";
    let model = with_sheet(sheet).unwrap();
    let (sin, cos) = 35f64.to_radians().sin_cos();
    let (sin_r, cos_r) = 30f64.to_radians().sin_cos();
    let axes = [
        DVec3::new(cos_r, 0.0, -sin_r),
        DVec3::new(-sin * sin_r, cos, -sin * cos_r),
        DVec3::new(cos * sin_r, sin, cos * cos_r),
    ];
    // Cell (3, 2, 4) of the drawing, whose origin is (4.5, 1, 0).
    let corner = DVec3::new(-1.5, 1.0, 4.0) * 0.125;
    let drawn = |p: [f64; 3]| corner + axes[0] * p[0] + axes[1] * p[1] + axes[2] * p[2];

    let part = &model.parts[2];
    let own = part.piece;
    assert_eq!((part.name.as_str(), own, part.solid), ("panel", 1, true));
    assert_eq!(part.room, Some(0));
    let rest = model.pieces[1].rest;
    let mesh = build(&model, 2).unwrap().mesh;
    let of = |screen: bool| {
        let mut found = Vec::new();
        for r in mesh.ranges.iter().filter(|r| r.piece == own) {
            let span = r.first_index as usize..(r.first_index + r.index_count) as usize;
            for v in mesh.indices[span]
                .iter()
                .map(|&i| mesh.vertices[i as usize])
            {
                if (v.kind == vx_core::ship_mesh::FaceKind::Screen as u8) == screen {
                    let p = DVec3::from(v.position_m.map(f64::from));
                    found.push((rest.point_out(p), v.face));
                }
            }
        }
        found
    };
    let mut met = [false; 8];
    let body = of(false);
    assert_eq!(body.len(), 6 * 6);
    for (p, face) in &body {
        let corners = (0..8).map(|i| {
            let on = |k: u32, size: f64| f64::from(i >> k & 1) * size;
            drawn([on(0, 0.25), on(1, 0.125), on(2, 0.0625)])
        });
        let (i, off_m) = corners
            .map(|c| c.distance(*p))
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert!(off_m < 1e-3, "{p} is {off_m} m off");
        met[i] = true;
        // The face's normal, turned as the renderer turns it, is that axis of the matrix.
        let axis = usize::from(*face) / 2;
        let sign = 1.0 - 2.0 * f64::from(face % 2);
        let normal = rest.turn * (DVec3::AXES[axis] * sign);
        assert!(normal.distance(axes[axis] * sign) < 1e-6);
        assert_eq!(i >> axis & 1 == 1, face % 2 == 0, "on the side it looks to");
    }
    assert_eq!(met, [true; 8]);

    let pieces: Vec<u16> = model.screens.iter().map(|s| s.piece).collect();
    assert_eq!(pieces, [0, own]);
    let screen = of(true);
    assert_eq!(screen.len(), 6);
    for (p, face) in &screen {
        assert_eq!(*face, 4, "it looks out of the front");
        let within = *p - drawn([0.0, 0.0, 0.0625]);
        let [x, y, z] = axes.map(|a| a.dot(within));
        assert!((0.0..0.25).contains(&x) && (0.0..0.125).contains(&y));
        // Drawn a hundredth of a cell before it.
        assert!((z - 0.00125).abs() < 1e-5, "{z}");
    }
}

/// The assets that ship: no sheet is needed to load, stand and be lit.
#[test]
fn the_drawings_in_the_repo_load_and_build() {
    for name in [
        "hauler",
        "shuttle",
        "escort",
        "explorer",
        "fuel-pump",
        "mothership",
    ] {
        let dir = repo("assets/models").join(name);
        let model = load(&dir).unwrap();
        assert_eq!(model.name, name);
        assert!(model.physics.dry_mass_kg > 0.0 && !model.physics.hull.is_empty());
        let built = build(&model, 4).unwrap();
        let light = &built.mesh.light;
        assert!(light.lamps.iter().any(|&t| t != 0), "{name} is dark");
    }
}

/// Those that are about the main ship at once (D107), as `Renderer::gpu_memory` counts them.
#[test]
fn all_ships_fit_the_budget() {
    let (mut bytes, mut ranges) = (0, 0);
    for name in ["hauler", "mothership", "shuttle", "escort", "explorer"] {
        let built = build(&load(&repo("assets/models").join(name)).unwrap(), 4).unwrap();
        bytes += built.mesh.bytes();
        ranges += built.mesh.ranges.len();
    }
    let all = vx_render::ship_gpu_bytes(bytes, ranges);
    println!("meshes {bytes}, {ranges} ranges, all {all} bytes");
    assert!(all < vx_core::Budgets::GPU_SHIP_BYTES, "{all}");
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
    assert!(error.contains("There are: crate, door, lean"), "{error}");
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
            "(docks: [(name: \"a\", door: \"lid\", centre: (0, 0, 0), outward: \"port\", up: \"up\")])",
            "dock \"a\": there is no door \"lid\"",
        ),
        (
            "(docks: [(name: \"a\", door: \"lid\", centre: (0, 0, 0), outward: \"up\", up: \"up\")])",
            "right angle",
        ),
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
            "There are: dial, gauge",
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
fn numbers_out_of_range_are_told() {
    let whole = std::fs::read_to_string(box_dir().join("sheet.ron")).unwrap();
    for (from, to, words) in [
        ("open_s: 1.5", "open_s: NaN", "door \"side\": open_s is NaN"),
        (
            "max_n: 20000",
            "max_n: -1",
            "thruster number 1: max_n is -1. It has to be 0 or more",
        ),
        ("max_deg: 90", "max_deg: -90", "max_deg over min_deg"),
        (
            "max_deg: 90",
            "max_deg: 90, steered_max_deg: 10",
            "steered_max_deg over max_deg",
        ),
        (
            "spring_n_m: 50000",
            "spring_n_m: 0",
            "leg number 1: spring_n_m is 0. It has to be over 0",
        ),
        ("travel_m: 0.3", "travel_m: 3", "travel_m over length_m"),
        (
            "strength: 1,",
            "strength: inf,",
            "lamps, number 2: strength",
        ),
        (
            "uv: (0, 0, 0.5, 1)",
            "uv: (0, 0, 512, 1)",
            "screens, number 1: a number of uv is 512",
        ),
        (
            "roughness: 0.9",
            "glow: 5",
            "#7a5c33 of crate: its strength is 5",
        ),
        ("dry_mass_kg: 1000", "dry_mass_kg: 0", "dry_mass_kg is 0"),
        ("cruise_m_s: 50", "cruise_m_s: inf", "cruise_m_s"),
        (
            "at: (vox: (0, 5, 5))",
            "at: (vox: (0, 1e9, 5))",
            "too far away",
        ),
    ] {
        assert!(whole.contains(from), "{from}");
        let error = with_sheet(&whole.replacen(from, to, 1)).unwrap_err();
        assert!(error.contains(words), "{to} gives: {error}");
    }
}

/// Builds what is not large, as damaged numbers may well make a large ship.
fn build_small(model: &ShipModel) -> bool {
    if model
        .parts
        .iter()
        .any(|p| (p.at_m - model.hull.at_m).abs().max_element() > 5.0)
        || crate::ship::build::Cells::around(model, 0, |_| true).len() > 100_000
    {
        return false;
    }
    let _ = build(model, 1);
    true
}

#[test]
fn damaged_files_never_panic_on_the_way_to_a_ship() {
    let bytes = std::fs::read(box_dir().join("art.vxm")).unwrap();
    let whole = std::fs::read_to_string(box_dir().join("sheet.ron")).unwrap();
    let mut built = 0;
    for i in 0..bytes.len() {
        for flip in [1, 0x40, 0xff] {
            let mut bad = bytes.clone();
            bad[i] ^= flip;
            let Ok(art) = art::decode(&bad) else { continue };
            if let Ok(model) = assemble("box".into(), art, sheet::parse(&whole).unwrap(), &whole) {
                built += u32::from(build_small(&model));
            }
        }
    }
    assert!(built > 100, "{built}");

    // Every number of the sheet in turn.
    let lines: Vec<&str> = whole.lines().collect();
    let mut loaded = 0;
    for (i, line) in lines.iter().enumerate() {
        let digit = |c: char| c.is_ascii_digit();
        if line.trim_start().starts_with("//") {
            continue;
        }
        for (at, _) in line.match_indices(digit) {
            if line[..at]
                .ends_with(|c: char| c.is_alphanumeric() || c == '.' || c == '_' || c == '#')
            {
                continue;
            }
            let end = line[at..]
                .find(|c: char| !digit(c) && c != '.')
                .map_or(line.len(), |e| at + e);
            for value in ["0", "-7", "1e300", "NaN", "999999"] {
                let changed = format!("{}{value}{}", &line[..at], &line[end..]);
                let mut all = lines.clone();
                all[i] = &changed;
                if let Ok(model) = with_sheet(&all.join("\n")) {
                    loaded += 1;
                    build_small(&model);
                }
            }
        }
    }
    assert!(loaded > 100, "{loaded}");
}

#[test]
fn a_hull_of_tiny_cells_or_a_far_part_is_refused_before_it_takes_memory() {
    let sound = load(&box_dir()).unwrap();
    let mut tiny = sound.clone();
    tiny.hull.voxel_m = 1.9e-6;
    assert!(build(&tiny, 1).is_err());
    let mut far = sound;
    far.parts[0].at_m = DVec3::splat(100.0);
    assert!(build(&far, 1).is_err());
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
