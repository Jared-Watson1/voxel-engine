use std::path::PathBuf;

use super::*;

/// The asset of `tools/test_asset/box.js`. `tools/test_asset.py` checks that the drawing still
/// gives these bytes.
fn path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/test_asset/box/art.vxm")
}

const WALL: [u8; 3] = [0x80; 3];
const GLASS: [u8; 3] = [0xa0, 0xc0, 0xd0];
const LAMP: [u8; 3] = [0xff, 0xf0, 0xd0];

/// The drawing's hull by hand, in its own cells.
fn drawn(x: u32, y: u32, z: u32) -> Option<[u8; 3]> {
    let within = |a: [u32; 3], b: [u32; 3]| {
        (a[0]..=b[0]).contains(&x) && (a[1]..=b[1]).contains(&y) && (a[2]..=b[2]).contains(&z)
    };
    if within([1, 1, 1], [6, 4, 8]) || within([7, 1, 2], [8, 3, 3]) {
        None
    } else if within([3, 3, 0], [4, 3, 0]) {
        Some(GLASS)
    } else if within([3, 5, 4], [3, 5, 5]) {
        Some(LAMP)
    } else {
        Some(WALL)
    }
}

fn paint(grid: &PartGrid, cell: u8) -> Option<Paint> {
    (cell != 0).then(|| grid.paints[cell as usize - 1])
}

#[test]
fn a_drawing_comes_out_as_it_was_drawn() {
    let art = read(&path()).unwrap();
    assert_eq!(art.voxel_m, 0.125);
    assert_eq!(art.origin, DVec3::new(4.5, 1.0, 0.0));
    let hull = &art.hull;
    assert_eq!(hull.size, UVec3::new(9, 6, 10));
    let mut i = 0;
    for z in 0..10 {
        for y in 0..6 {
            for x in 0..9 {
                let at = (x, y, z);
                let own = paint(hull, hull.cells[i]);
                assert_eq!(own.map(|p| p.rgb), drawn(x, y, z), "{at:?}");
                let room = (1..=6).contains(&x) && (1..=4).contains(&y) && (1..=8).contains(&z);
                assert_eq!(art.inner[i], u8::from(room), "{at:?}");
                let lining = paint(hull, art.inside[i]).map(|p| p.rgb);
                let wall = drawn(x, y, z) == Some(WALL);
                assert_eq!(lining, wall.then_some([0xc0, 0x40, 0x20]), "{at:?}");
                i += 1;
            }
        }
    }
}

#[test]
fn paints_keep_their_colour_and_kind() {
    let art = read(&path()).unwrap();
    let kind = |rgb| {
        let paints = &art.hull.paints;
        paints.iter().find(|p| p.rgb == rgb).unwrap().kind
    };
    assert!(matches!(kind(WALL), PaintKind::Solid { .. }));
    assert_eq!(kind(GLASS), PaintKind::Glass { opacity: 0.4 });
    assert_eq!(kind(LAMP), PaintKind::Lamp { strength: 2.0 });
    let glow = art.parts[1].grid.paints[1];
    assert_eq!(glow.rgb, [0x30, 0xff, 0x80]);
    assert_eq!(glow.kind, PaintKind::Glow { strength: 1.5 });
}

#[test]
fn parts_lamps_and_screens_keep_their_places() {
    let art = read(&path()).unwrap();
    let [crate_, leaf, panel] = art.parts.as_slice() else {
        panic!("{} parts", art.parts.len());
    };
    assert_eq!((crate_.name.as_str(), crate_.group.as_str()), ("crate", ""));
    assert_eq!((crate_.voxel, crate_.solid), (0.25, true));
    assert_eq!(crate_.at, DVec3::new(2.0, 1.0, 6.0));
    // The lid is the top layer.
    for (i, &c) in crate_.grid.cells.iter().enumerate() {
        let lid = i / 4 % 4 == 3;
        let rgb = if lid {
            [0xd0, 0x8a, 0x2e]
        } else {
            [0x7a, 0x5c, 0x33]
        };
        assert_eq!(paint(&crate_.grid, c).unwrap().rgb, rgb);
    }
    assert_eq!((leaf.name.as_str(), leaf.group.as_str()), ("leaf", "door"));
    assert_eq!((leaf.voxel, leaf.at), (0.5, DVec3::new(7.0, 1.0, 2.0)));
    assert_eq!(leaf.grid.size, UVec3::new(2, 6, 4));
    assert!(crate_.turn.is_none() && leaf.turn.is_none());
    assert_eq!(panel.group, "lean");
    assert_eq!((panel.voxel, panel.at), (0.5, DVec3::ZERO));
    let (turn, shift) = panel.turn.unwrap();
    assert!(shift.distance(DVec3::new(3.0, 2.0, 4.0)) < 1e-9, "{shift}");
    let (lean, round) = (35f64.to_radians(), 30f64.to_radians());
    let drawn = DQuat::from_rotation_y(round) * DQuat::from_rotation_x(-lean);
    assert!(turn.dot(drawn).abs() > 1.0 - 1e-12, "{turn} for {drawn}");

    let lamp = art.lamps[0];
    assert_eq!(lamp.at, DVec3::new(3.5, 4.5, 5.0));
    assert_eq!(lamp.colour, DVec3::new(1.0, 0.9, 0.7));
    assert_eq!((lamp.strength, lamp.reach), (2.0, 8.0));
    assert_eq!((art.lamps.len(), art.low_lamps.len()), (1, 1));
    // The drawing begins at the upper left, the engine at the lower left.
    assert_eq!(art.screens[0].name, "dial");
    let corners = [[2.0, 2.0], [4.0, 2.0], [4.0, 3.0], [2.0, 3.0]];
    assert_eq!(
        art.screens[0].corners,
        corners.map(|[x, y]| DVec3::new(x, y, 1.1))
    );
}

#[test]
fn a_file_of_format_1_still_loads() {
    let old = path().with_file_name("../box_format_1.vxm");
    let old = read(&old).unwrap();
    let mut now = read(&path()).unwrap();
    // What the drawing has got since.
    now.parts.pop();
    now.screens.pop();
    assert_eq!(old, now);
}

#[test]
fn a_cut_file_is_an_error() {
    let bytes = std::fs::read(path()).unwrap();
    for length in 0..bytes.len() {
        assert!(decode(&bytes[..length]).is_err(), "{length} bytes");
    }
    let mut longer = bytes;
    longer.push(0);
    assert!(decode(&longer).is_err());
}

#[test]
fn a_foreign_or_newer_file_says_so() {
    let mut bytes = std::fs::read(path()).unwrap();
    assert!(
        decode(b"PNG and so on")
            .unwrap_err()
            .contains("not a file of tools/asset")
    );
    bytes[MAGIC.len()] = 4;
    let error = decode(&bytes).unwrap_err();
    assert!(
        error.contains("format 4") && error.contains("build it again"),
        "{error}"
    );
    let missing = read(Path::new("/no/such/art.vxm")).unwrap_err().to_string();
    assert!(missing.contains("/no/such/art.vxm"), "{missing}");
}

/// The box's art with its hull cell of another size.
#[test]
fn a_cell_size_that_makes_no_sense_is_refused() {
    let mut bytes = std::fs::read(path()).unwrap();
    let at = MAGIC.len() + 1 + 32;
    for (size, good) in [
        (0.125, true),
        (1.9e-6, false),
        (1e9, false),
        (f64::NAN, false),
    ] {
        bytes[at..at + 8].copy_from_slice(&f64::to_le_bytes(size));
        assert_eq!(decode(&bytes).is_ok(), good, "{size}");
    }
}

/// A grid is stored once for all parts that have it, and still counts for each.
#[test]
fn many_parts_of_one_large_grid_are_refused_before_they_take_memory() {
    let mut b = MAGIC.to_vec();
    b.push(1);
    b.extend([0; 32]);
    for v in [0.125f64, 0.0, 0.0, 0.0] {
        b.extend(v.to_le_bytes());
    }
    let run = |b: &mut Vec<u8>, n: u64, value: u8| {
        let mut code = n * 4;
        while code > 127 {
            b.push(code as u8 | 128);
            code >>= 7;
        }
        b.extend([code as u8, value]);
    };
    // One hull cell without paints, its two masks, and an empty grid of 128 cubed.
    b.extend([1, 1, 1, 0]);
    (0..3).for_each(|_| run(&mut b, 1, 0));
    b.push(1);
    b.extend([128, 1, 128, 1, 128, 1, 0]);
    run(&mut b, 128 * 128 * 128, 0);
    let parts = |count: u8| {
        let mut b = b.clone();
        b.push(count);
        for _ in 0..count {
            b.extend([0, 0, 0, 0]);
            for v in [1.0f64, 0.0, 0.0, 0.0] {
                b.extend(v.to_le_bytes());
            }
        }
        b.extend([0, 0, 0]);
        decode(&b)
    };
    assert_eq!(parts(3).unwrap().parts.len(), 3);
    assert_eq!(parts(127).unwrap_err(), BROKEN);
}

#[test]
fn a_damaged_file_never_panics() {
    let bytes = std::fs::read(path()).unwrap();
    for i in MAGIC.len()..bytes.len() {
        for flip in [1, 0x40, 0x80, 0xff] {
            let mut bad = bytes.clone();
            bad[i] ^= flip;
            // Many changes still make a valid file: another colour or another place.
            if let Ok(art) = decode(&bad) {
                assert!(
                    art.hull
                        .cells
                        .iter()
                        .all(|&c| c as usize <= art.hull.paints.len())
                );
            }
        }
    }
}
