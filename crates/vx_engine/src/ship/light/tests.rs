use super::*;
use crate::ship::model::{Door, Paint, Part};
use crate::ship::testship::{
    AT_M, BACK, FRONT, PASSAGE, SIZE, VOXEL_M, WINDOW, block_m, filled, solid, test_ship,
    without_passage, without_window,
};

struct Baked {
    model: ShipModel,
    faces: Faces,
    map: ShipLightMap,
}

/// A texel as it is seen: its face, the place on it in ship space and its light.
struct Seen<'a> {
    quad: &'a Quad,
    at_m: DVec3,
    lamps: Vec3,
    low: Vec3,
    open: f32,
}

fn decode(word: u32) -> Vec3 {
    let scale = 2f32.powi((word >> 27) as i32 - 24);
    Vec3::from_array([0, 9, 18].map(|s| (word >> s & 511) as f32 * scale))
}

fn baked(model: ShipModel) -> Baked {
    let faces = Faces::new(&model).unwrap();
    let map = bake(&model, &faces, 4);
    Baked { model, faces, map }
}

impl Baked {
    fn texels(&self) -> Vec<Seen<'_>> {
        let mut out = Vec::new();
        for quad in &self.faces.quads {
            let (corner, voxel) = match quad.grid {
                0 => (AT_M, VOXEL_M),
                g => {
                    let part = &self.model.parts[g as usize - 1];
                    (part.at_m, part.voxel_m)
                }
            };
            let (d, u, w) = axes(quad.face);
            for b in 0..quad.texels[1] {
                for a in 0..quad.texels[0] {
                    let mut at = DVec3::from_array(quad.low.map(f64::from));
                    at[d] += f64::from(u8::from(looks_ahead(quad.face)));
                    for (k, (t, axis)) in [(a, u), (b, w)].into_iter().enumerate() {
                        let share = if quad.texels[k] == 1 {
                            0.5
                        } else {
                            f64::from(t) / f64::from(quad.texels[k] - 1)
                        };
                        at[axis] += share * f64::from(quad.cells[k]);
                    }
                    let i = ((quad.at[1] + b) * self.map.size.0 + quad.at[0] + a) as usize;
                    out.push(Seen {
                        quad,
                        at_m: corner + at * voxel,
                        lamps: decode(self.map.lamps[i]),
                        low: decode(self.map.low[i]),
                        open: f32::from(self.map.openness[i]) / 255.0,
                    });
                }
            }
        }
        out
    }
}

/// Faces of the hull and of the parts that stand in a room or on the outside for good.
fn fixed(seen: &Seen, ship: &Baked) -> bool {
    seen.quad.grid == 0 || ship.model.parts[seen.quad.grid as usize - 1].name != "door leaf"
}

#[test]
fn light_words_hold_a_light_to_a_five_hundredth_of_its_brightest_colour() {
    for light in [
        Vec3::new(1.0, 0.5, 0.25),
        Vec3::new(0.999_9, 0.0, 0.3),
        Vec3::new(1023.9, 511.9, 3.0),
        Vec3::splat(3e-4),
    ] {
        let error = (decode(rgb9e5(light.to_array())) - light)
            .abs()
            .max_element();
        assert!(error <= light.max_element() / 500.0, "{light}: {error}");
    }
}

#[test]
fn a_ship_without_a_window_is_closed_to_the_sky() {
    let ship = baked(without_window(test_ship()));
    let texels = ship.texels();
    let inside: Vec<_> = texels
        .iter()
        .filter(|s| s.quad.room != 0 && fixed(s, &ship))
        .collect();
    assert!(inside.len() > 1000);
    for s in inside {
        assert_eq!(s.open, 0.0, "{} face {}", s.at_m, s.quad.face);
    }
}

#[test]
fn the_sky_reaches_only_what_the_window_looks_at() {
    let ship = baked(test_ship());
    let window = block_m(&WINDOW);
    let texels = ship.texels();
    let mut most = 0.0f32;
    for s in texels
        .iter()
        .filter(|s| s.quad.room != 0 && s.quad.grid == 0 && !is_window(s.quad))
    {
        // The window's own wall and everything behind the partition's shadow of the passage.
        let same_wall = s.quad.face == 0 && s.at_m.x < window.centre_m.x + 0.2;
        let far_back = s.quad.room == BACK + 1 && s.at_m.x < -1.2 && s.quad.face != 5;
        if same_wall || far_back {
            assert!(s.open < 0.02, "{} face {}: {}", s.at_m, s.quad.face, s.open);
        }
        if s.quad.room == FRONT + 1 {
            most = most.max(s.open);
        }
    }
    // The wall across, 3 m from 0.75 m2 of window, sees it under about 3 % of its light; the
    // reveal and the floor below see more.
    assert!(most > 0.03 && most < 0.6, "{most}");
    // The top of the hull sees half a world, all of its hemisphere.
    let roof = texels
        .iter()
        .filter(|s| s.quad.grid == 0 && s.quad.room == 0 && s.quad.face == 2)
        .filter(|s| s.at_m.y > 2.7);
    for s in roof {
        assert_eq!(s.open, 1.0);
    }
}

fn is_window(quad: &Quad) -> bool {
    matches!(quad.paint.kind, PaintKind::Glass { .. })
}

#[test]
fn no_lamp_light_reaches_the_outside() {
    let ship = baked(test_ship());
    let texels = ship.texels();
    // The faces around the glass are in the window, which the lamps shine out of.
    let window = block_m(&WINDOW);
    let outside: Vec<_> = texels
        .iter()
        .filter(|s| s.quad.room == 0 && !is_window(s.quad))
        .filter(|s| window.distance_m(s.at_m) > 1e-6 || s.quad.face == 1)
        .collect();
    assert!(outside.len() > 1000);
    assert!(outside.iter().any(|s| s.quad.grid != 0), "the ramp too");
    for s in outside {
        assert_eq!(s.lamps, Vec3::ZERO, "{} face {}", s.at_m, s.quad.face);
        assert_eq!(s.low, Vec3::ZERO, "{} face {}", s.at_m, s.quad.face);
    }
}

#[test]
fn a_wall_keeps_the_lamp_from_the_next_room() {
    let ship = baked(without_passage(test_ship()));
    let texels = ship.texels();
    let lit = |room: u8| {
        let of: Vec<f32> = texels
            .iter()
            .filter(|s| s.quad.room == room + 1 && s.quad.grid == 0 && !is_window(s.quad))
            .map(|s| s.lamps.x)
            .collect();
        of.iter().sum::<f32>() / of.len() as f32
    };
    // The front room keeps only the orange strip of its seat.
    assert!(lit(BACK) > 0.1, "{}", lit(BACK));
    assert!(lit(FRONT) < 0.02 * lit(BACK), "{}", lit(FRONT));
    let without_glow = {
        let mut model = without_passage(test_ship());
        model.parts.retain(|p| p.name != "seat");
        baked(model)
    };
    for s in without_glow.texels() {
        if s.quad.room == FRONT + 1 {
            assert_eq!(s.lamps, Vec3::ZERO, "{}", s.at_m);
        }
    }
}

#[test]
fn a_shut_door_between_two_rooms_keeps_the_lamp_out_of_the_doorway_too() {
    let mut model = test_ship();
    model.parts.retain(|p| p.name != "seat");
    // The doorway's layer next to the front room is the front room's.
    let front = PASSAGE[2].start;
    for y in PASSAGE[1].clone() {
        for x in PASSAGE[0].clone() {
            model.hull.room[(x + SIZE.x * (y + SIZE.y * front)) as usize] = FRONT + 1;
        }
    }
    model.doors.push(Door {
        name: "bulkhead".into(),
        way: block_m(&PASSAGE),
        out: DVec3::NEG_Z,
        ramp: None,
        open_s: 1.0,
    });
    let ship = baked(model);
    let way = block_m(&PASSAGE);
    let mut in_the_way = 0;
    let mut lit_behind = 0.0f32;
    for s in ship.texels().iter().filter(|s| s.quad.grid == 0) {
        if s.quad.room == FRONT + 1 {
            assert_eq!(s.lamps, Vec3::ZERO, "{} face {}", s.at_m, s.quad.face);
            in_the_way += usize::from(way.distance_m(s.at_m) < 1e-6);
        } else if s.quad.room == BACK + 1 && way.distance_m(s.at_m) < 1e-6 {
            lit_behind = lit_behind.max(s.lamps.x);
        }
    }
    assert!(in_the_way > 40, "{in_the_way}");
    assert!(lit_behind > 0.05, "{lit_behind}");
}

/// The leaf stands in the doorway: its one face belongs to the room, its other to the open.
#[test]
fn a_door_leaf_sees_the_sky_on_its_outer_face_alone() {
    let model = without_window(test_ship());
    let leaf = 1 + model
        .parts
        .iter()
        .position(|p| p.name == "door leaf")
        .unwrap();
    let out = model.doors[0].out;
    let ship = baked(model);
    let texels = ship.texels();
    let mut seen = [0; 2];
    for s in texels.iter().filter(|s| s.quad.grid as usize == leaf) {
        let looks = super::normal_of(s.quad.face).as_dvec3().dot(out);
        if looks < 0.0 {
            assert_eq!(s.open, 0.0, "{}", s.at_m);
            seen[0] += 1;
        } else if looks > 0.0 {
            assert!(s.open > 0.3, "{}: {}", s.at_m, s.open);
            seen[1] += 1;
        }
    }
    assert!(seen[0] > 10 && seen[1] > 10, "{seen:?}");
}

/// A plate in two colours by turns, so that each of its voxels is a face, across the room from
/// the window: which rays find the window differs from cell to cell.
#[test]
fn the_daylight_on_a_part_of_many_faces_has_no_patches() {
    let mut model = test_ship();
    let paints = [120, 160]
        .map(|grey| crate::ship::testship::solid([grey; 3]))
        .to_vec();
    let plate = filled(glam::UVec3::new(1, 12, 12), paints, |c| {
        1 + ((c.y + c.z) % 2) as u8
    });
    let window = block_m(&WINDOW).centre_m;
    let side = -window.x.signum();
    let at_m = DVec3::new(side * 0.5, window.y - 0.75, window.z - 0.75);
    model.parts.push(Part {
        voxel_m: 0.125,
        room: Some(FRONT),
        solid: false,
        ..back_room_part(plate, at_m)
    });
    let grid = model.parts.len();
    let ship = baked(model);
    let texels = ship.texels();
    let towards = u8::from(side > 0.0);
    let plate: Vec<_> = texels
        .iter()
        .filter(|s| s.quad.grid as usize == grid && s.quad.face == towards)
        .collect();
    assert!(plate.len() >= 144);
    let mean = plate.iter().map(|s| s.open).sum::<f32>() / plate.len() as f32;
    assert!(mean > 0.02, "{mean}");
    for (i, a) in plate.iter().enumerate() {
        for b in &plate[i + 1..] {
            if a.at_m.distance(b.at_m) < 0.13 {
                let step = (a.open - b.open).abs();
                assert!(step < 0.015, "{} to {}: {step}", a.at_m, b.at_m);
            }
        }
    }
}

/// The test ship with nothing that shines but these parts of 1/32 m in the back room.
fn with_parts_alone(parts: Vec<Part>) -> Baked {
    let mut model = without_window(test_ship());
    (model.lamps, model.low_lamps) = (Vec::new(), Vec::new());
    model.parts = parts;
    baked(model)
}

fn back_room_part(grid: crate::ship::model::PartGrid, at_m: DVec3) -> Part {
    Part {
        name: "part".into(),
        grid,
        voxel_m: 1.0 / 32.0,
        at_m,
        piece: 0,
        room: Some(BACK),
        solid: true,
        shell: false,
    }
}

fn brightest_floor(ship: &Baked) -> f32 {
    ship.texels()
        .iter()
        .filter(|s| s.quad.grid == 0 && s.quad.face == 2 && s.quad.room == BACK + 1)
        .map(|s| s.low.x)
        .fold(0.0, f32::max)
}

const WHITE_GLOW: Paint = Paint {
    rgb: [255; 3],
    kind: PaintKind::Glow { strength: 1.0 },
};

#[test]
fn a_strip_that_hardly_fills_its_cells_still_gives_light() {
    // 1 m long, one voxel thick: a sixteenth of each cell.
    let strip = filled(glam::UVec3::new(32, 1, 1), vec![WHITE_GLOW], |_| 1);
    let ship = with_parts_alone(vec![back_room_part(strip, DVec3::new(-0.5, 0.75, 1.5))]);
    // 0.6 over 1/32 m2 seen from 0.5 m: 0.6 / 32 / (pi 0.25) = 0.024, about two thirds of it
    // for the length of the strip.
    let light = brightest_floor(&ship);
    assert!((0.008..0.035).contains(&light), "{light}");
}

#[test]
fn parts_that_share_a_cell_keep_their_glow_in_any_order() {
    let at = DVec3::new(-0.5, 0.75, 1.5);
    let strip = filled(glam::UVec3::new(32, 1, 4), vec![WHITE_GLOW], |_| 1);
    let block = filled(glam::UVec3::new(32, 3, 4), vec![solid([200; 3])], |_| 1);
    let strip = back_room_part(strip, at);
    let block = back_room_part(block, at + DVec3::Y / 32.0);
    let one = brightest_floor(&with_parts_alone(vec![strip.clone(), block.clone()]));
    let other = brightest_floor(&with_parts_alone(vec![block, strip]));
    assert!(one > 0.03, "{one}");
    assert_eq!(one, other);
}

#[test]
fn the_floor_under_a_lamp_gets_its_light_and_the_bounces() {
    let mut model = test_ship();
    model.parts.clear();
    let lamp = model.lamps[0];
    let ship = baked(model);
    let texels = ship.texels();
    let under = texels
        .iter()
        .filter(|s| s.quad.grid == 0 && s.quad.face == 2 && s.quad.room == BACK + 1)
        .min_by(|a, b| {
            let r = |s: &Seen| s.at_m.distance(lamp.at_m.with_y(AT_M.y + 0.25));
            r(a).total_cmp(&r(b))
        })
        .unwrap();
    let r = (lamp.at_m.y - 0.25) as f32 / lamp.reach_m;
    let direct = lamp.strength * lamp.colour[0] * (1.0 - r / 3.2) / (1.0 + r * r);
    let ratio = under.lamps.x / direct;
    assert!((1.0..2.0).contains(&ratio), "{ratio}");
    // The low lamp is red and stays when the lamps go out.
    assert!(under.low.x > 0.0 && under.low.z < 0.3 * under.low.x);
}

#[test]
fn a_glowing_part_lights_the_room_with_the_lamps_off() {
    let mut model = test_ship();
    model.low_lamps.clear();
    model.lamps.clear();
    let ship = baked(model);
    let brightest = ship
        .texels()
        .iter()
        .filter(|s| s.quad.grid == 0 && s.quad.room == FRONT + 1)
        .map(|s| s.low)
        .fold(Vec3::ZERO, Vec3::max);
    // The strip is 0.5 m by 1/32 m and gives off 0.6. The front wall 0.75 m before it sees it
    // under 0.5 / 32 / (pi 0.75^2) = 0.9 % of its light: 0.005, less for the rays that miss.
    assert!((0.002..0.02).contains(&brightest.x), "{brightest}");
    assert!(brightest.x > 3.0 * brightest.z, "{brightest}");
}

#[test]
fn the_light_runs_on_over_the_edges_of_merged_faces() {
    // One paint inside or two in a checker: same colour, so the same light on the floor.
    let plain = baked(test_ship());
    let mut model = test_ship();
    let twin = model.hull.grid.paints[1];
    model.hull.grid.paints.push(twin);
    for (i, inside) in model.hull.inside.iter_mut().enumerate() {
        if *inside == 2 && (i / 4 + i / 28 / 22 / 4).is_multiple_of(2) {
            *inside = 5;
        }
    }
    let split = baked(model);
    assert!(split.faces.quads.len() > plain.faces.quads.len() + 100);
    let floor = |ship: &Baked| {
        let mut texels: Vec<_> = ship
            .texels()
            .iter()
            .filter(|s| s.quad.grid == 0 && s.quad.face == 2 && s.quad.room == BACK + 1)
            .map(|s| {
                let key = (s.at_m * 64.0).round().as_ivec3().to_array();
                (key, s.lamps.to_array().map(f32::to_bits))
            })
            .collect();
        texels.sort_unstable();
        texels.dedup();
        texels
    };
    assert_eq!(floor(&plain), floor(&split));
}

#[test]
fn the_light_does_not_depend_on_the_number_of_threads() {
    let model = test_ship();
    let faces = Faces::new(&model).unwrap();
    let one = bake(&model, &faces, 1);
    assert!(one.lamps.iter().any(|&l| l != 0));
    for threads in [2, 3, 7] {
        assert!(bake(&model, &faces, threads) == one, "{threads} threads");
    }
}

/// A wall across from a small window that glows, as the hangar's by night: each voxel gets the light
/// that the window's size and place make, and no two side by side differ more than those of a
/// smooth light do.
#[test]
fn a_small_light_far_off_leaves_no_patches() {
    const SIDE: u32 = 40;
    const AWAY: u32 = 24;
    // Two walls that face each other; the window is 3 by 2 voxels in the near one.
    let grey = solid([128; 3]);
    let walls = filled(
        glam::UVec3::new(SIDE, SIDE, AWAY + 2),
        vec![grey, WHITE_GLOW],
        |c| match c.z {
            0 if (18..21).contains(&c.x) && (19..21).contains(&c.y) => 2,
            z if z == 0 || z == AWAY + 1 => 1,
            _ => 0,
        },
    );
    let part = Part {
        voxel_m: 0.5,
        shell: true,
        ..back_room_part(walls, DVec3::ZERO)
    };
    let scene = Scene::new(&as_hull(&part));
    let light = HullLight::solve(&scene, 4);
    let size = scene.cells.size;
    let mut wall = vec![0.0; (SIDE * SIDE) as usize];
    for (face, lit) in scene.faces.iter().zip(&light.lit) {
        let c = face.cell as usize;
        let [x, y, z] = [c % size[0], c / size[0] % size[1], c / (size[0] * size[1])];
        if face.face == 5 && z == AWAY as usize + 2 {
            wall[x - 1 + (y - 1) * SIDE as usize] = lit.bounced[0].x;
        }
    }
    let at = |x: u32, y: u32| wall[(x + y * SIDE) as usize];
    // 0.6 over 6 voxels, 24 voxels away: 0.6 * 6 / (pi 24^2) = 0.002.
    let middle = at(19, 19);
    assert!((0.0018..0.0024).contains(&middle), "{middle}");
    for (x, y) in (1..SIDE - 1).flat_map(|y| (1..SIDE - 1).map(move |x| (x, y))) {
        for next in [at(x + 1, y), at(x, y + 1)] {
            let step = (at(x, y) - next).abs();
            assert!(step < 0.08 * middle, "{x} {y}: {step} of {middle}");
        }
    }
}
