use super::*;
use crate::ship::testship::{
    AT_M, BACK, FRONT, VOXEL_M, WINDOW, block_m, test_ship, without_passage, without_window,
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
        let error = (decode(rgb9e5(light)) - light).abs().max_element();
        assert!(error <= light.max_element() / 500.0, "{light}: {error}");
    }
    // The format of the graphics APIs: 1.0 is a mantissa of 256 with an exponent of 16.
    assert_eq!(rgb9e5(Vec3::X), 256 | 16 << 27);
    assert_eq!(rgb9e5(Vec3::ZERO), 0);
    assert_eq!(rgb9e5(Vec3::splat(f32::NAN)), 0);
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
