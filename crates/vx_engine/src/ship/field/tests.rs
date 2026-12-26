use super::*;
use crate::ship::testship::{AT_M, BACK, FRONT, PASSAGE, VOXEL_M, block_m, test_ship};

/// The solid cells on a lattice that continues the hull's, by the rule of the brief, and the
/// distances to them by trying them all.
struct Brute {
    solid: Vec<[i32; 3]>,
    is_solid: std::collections::HashSet<[i32; 3]>,
}

impl Brute {
    fn new(model: &ShipModel) -> Self {
        let mut is_solid = std::collections::HashSet::new();
        let size = model.hull.grid.size.as_ivec3();
        for z in 0..size.z {
            for y in 0..size.y {
                for x in 0..size.x {
                    if model.hull.grid.cells[(x + size.x * (y + size.y * z)) as usize] != 0 {
                        is_solid.insert([x, y, z]);
                    }
                }
            }
        }
        for part in model.parts.iter().filter(|p| p.solid) {
            let mut count = std::collections::HashMap::new();
            let size = part.grid.size;
            for z in 0..size.z {
                for y in 0..size.y {
                    for x in 0..size.x {
                        let i = (x + size.x * (y + size.y * z)) as usize;
                        if part.grid.cells[i] != 0 {
                            let centre = part.at_m
                                + (glam::UVec3::new(x, y, z).as_dvec3() + 0.5) * part.voxel_m;
                            let cell = ((centre - AT_M) / VOXEL_M).floor().as_ivec3();
                            *count.entry(cell.to_array()).or_insert(0) += 1;
                        }
                    }
                }
            }
            // 64 voxels of 1/32 m fill a cell of 1/8 m.
            is_solid.extend(count.iter().filter(|(_, n)| **n >= 12).map(|(c, _)| *c));
        }
        Self {
            solid: is_solid.iter().copied().collect(),
            is_solid,
        }
    }

    fn squared(a: [i32; 3], b: [i32; 3]) -> f64 {
        let gap = |k: usize| (f64::from((a[k] - b[k]).abs()) - 0.5).max(0.0);
        (0..3).map(|k| gap(k) * gap(k)).sum()
    }

    fn at(&self, c: [i32; 3]) -> f64 {
        if !self.is_solid.contains(&c) {
            let least = self.solid.iter().map(|&s| Self::squared(c, s));
            return least.fold(f64::INFINITY, f64::min).sqrt() * VOXEL_M;
        }
        // Nothing in the ship is further than 12 cells from an empty one.
        let mut least = f64::INFINITY;
        for z in -12..=12 {
            for y in -12..=12 {
                for x in -12..=12 {
                    let other = [c[0] + x, c[1] + y, c[2] + z];
                    if !self.is_solid.contains(&other) {
                        least = least.min(Self::squared(c, other));
                    }
                }
            }
        }
        -least.sqrt() * VOXEL_M
    }
}

fn centre_m(c: [i32; 3]) -> DVec3 {
    AT_M + (glam::IVec3::from_array(c).as_dvec3() + 0.5) * VOXEL_M
}

/// Numbers from 0 to 1, the same in every run.
fn numbers() -> impl FnMut() -> f64 {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[test]
fn the_field_is_exact_at_the_centres_of_the_cells() {
    let model = test_ship();
    let field = HullField::new(&model, 3);
    let brute = Brute::new(&model);
    let size = model.hull.grid.size.as_ivec3();
    let (mut inside, mut tried) = (0, 0);
    for i in (0..(size + 24).element_product()).step_by(41) {
        let (w, h) = (size.x + 24, size.y + 24);
        let c = [i % w - 12, i / w % h - 12, i / (w * h) - 12];
        let expected = brute.at(c);
        let got = field.distance_m(centre_m(c));
        assert!(
            (got - expected).abs() < 1e-6,
            "{c:?}: {got}, not {expected}"
        );
        inside += i32::from(expected < 0.0);
        tried += 1;
    }
    assert!(tried > 4000 && inside > 200, "{tried} {inside}");
}

#[test]
fn between_the_centres_the_field_is_their_blend() {
    let model = test_ship();
    let field = HullField::new(&model, 2);
    let brute = Brute::new(&model);
    let mut number = numbers();
    let extent = model.hull.grid.size.as_dvec3() * VOXEL_M + 2.0;
    for _ in 0..500 {
        let p = AT_M - 1.0 + extent * DVec3::new(number(), number(), number());
        let g = (p - AT_M) / VOXEL_M - 0.5;
        let low = g.floor();
        let f = g - low;
        let mut expected = 0.0;
        for corner in 0..8 {
            let step = [corner & 1, corner >> 1 & 1, corner >> 2];
            let share: f64 = (0..3)
                .map(|k| if step[k] == 1 { f[k] } else { 1.0 - f[k] })
                .product();
            let c = [0, 1, 2].map(|k| low[k] as i32 + step[k]);
            expected += share * brute.at(c);
        }
        let got = field.distance_m(p);
        assert!((got - expected).abs() < 1e-6, "{p}: {got}, not {expected}");
    }
}

#[test]
fn far_from_the_ship_the_field_never_says_too_much() {
    let model = test_ship();
    let field = HullField::new(&model, 1);
    let brute = Brute::new(&model);
    let mut number = numbers();
    for _ in 0..300 {
        let way = DVec3::new(number() - 0.5, number() - 0.5, number() - 0.5).normalize();
        let p = way * (4.0 + 20.0 * number());
        let to_cube = |c: &[i32; 3]| {
            ((p - centre_m(*c)).abs() - 0.5 * VOXEL_M)
                .max(DVec3::ZERO)
                .length()
        };
        let truth = brute
            .solid
            .iter()
            .map(to_cube)
            .fold(f64::INFINITY, f64::min);
        let got = field.distance_m(p);
        assert!(got <= truth + 0.005, "{p}: {got}, {truth}");
        assert!(got > 0.6 * truth, "{p}: {got}, {truth}");
    }
}

#[test]
fn at_least_a_metre_and_a_half_around_the_ship_is_exact() {
    let model = test_ship();
    let field = HullField::new(&model, 1);
    let end = AT_M + model.hull.grid.size.as_dvec3() * VOXEL_M;
    let middle = (AT_M + end) * 0.5;
    for k in 0..3 {
        for (plane, sign) in [(AT_M[k], -1.0), (end[k], 1.0)] {
            let mut p = middle;
            p[k] = plane + sign * 1.5;
            assert!((field.distance_m(p) - 1.5).abs() < 0.005, "{p}");
        }
    }
}

#[test]
fn a_walker_fits_through_the_doorway_and_not_through_a_wall() {
    const RADIUS_M: f64 = 0.4;
    let field = HullField::new(&test_ship(), 1);
    let doorway = block_m(&PASSAGE);
    let along = |x: f64, y: f64| {
        (0..=80)
            .map(|i| field.distance_m(DVec3::new(x, y, -1.2 + 0.025 * f64::from(i))))
            .fold(f64::INFINITY, f64::min)
    };
    for y in [0.25 + RADIUS_M + 0.1, 1.0, 1.55] {
        assert!(along(doorway.centre_m.x, y) > RADIUS_M, "at {y} m");
    }
    assert!(along(doorway.centre_m.x + 1.0, 1.0) < 0.0);
    // Nor with a shoulder in the frame.
    assert!(along(doorway.centre_m.x + 0.4, 1.0) < RADIUS_M);
}

#[test]
fn a_point_knows_its_room() {
    let model = test_ship();
    let field = HullField::new(&model, 1);
    assert_eq!(field.room_at(DVec3::new(0.0, 1.0, -2.0)), Some(FRONT));
    assert_eq!(field.room_at(DVec3::new(0.0, 1.0, 2.0)), Some(BACK));
    let table = DVec3::new(-0.5, 0.95, 1.8);
    assert_eq!(field.room_at(table), Some(BACK), "in the table");
    assert_eq!(field.room_at(AT_M + 0.1), None, "in the hull");
    for far in [DVec3::Y * 4.0, DVec3::splat(-900.0), DVec3::splat(900.0)] {
        assert_eq!(field.room_at(far), None);
    }
}

#[test]
fn the_field_does_not_depend_on_the_number_of_threads() {
    let model = test_ship();
    let one = HullField::new(&model, 1);
    assert!(one == HullField::new(&model, 2) && one == HullField::new(&model, 7));
}
