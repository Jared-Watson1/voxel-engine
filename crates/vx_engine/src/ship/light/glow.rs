//! The light straight from the hull's faces that glow, its windows and signs.

use std::collections::BTreeMap;
use std::f32::consts::PI;

use glam::Vec3;

/// Edge in cells of the squares whose glowing faces count as one from far off.
const BLOCK: f32 = 4.0;
/// Cells from which on they do. A tenth of the light at the most jumps there, see the tests.
const FAR: f32 = 16.0;

/// A glowing face, or those of a square in one plane.
#[derive(Debug, Clone, Copy)]
struct Glow {
    /// Just before the face, in the middle of them.
    at: Vec3,
    /// What to look at to see it: before the face nearest to `at`, which may lie in the hull.
    seen_at: Vec3,
    normal: Vec3,
    /// Radiosity with the lamps on and with them off, times the area.
    light: [Vec3; 2],
    /// In faces of a cell.
    area: f32,
}

impl Glow {
    /// Its light at a face, `to` it in cells from there: the form factor of a disc, which holds
    /// close by too.
    fn share(&self, to: Vec3, normal: Vec3) -> f32 {
        let r2 = to.length_squared();
        let (here, there) = (normal.dot(to), -self.normal.dot(to));
        if here <= 0.0 || there <= 0.0 {
            return 0.0;
        }
        here * there / (r2 * (PI * r2 + self.area))
    }
}

pub(super) struct Glows(Vec<(Glow, Vec<Glow>)>);

impl Glows {
    /// From the place, the side, the normal and the radiosity of each glowing face.
    pub(super) fn new(faces: impl Iterator<Item = (Vec3, u8, Vec3, [Vec3; 2])>) -> Self {
        let mut blocks: BTreeMap<_, Vec<Glow>> = BTreeMap::new();
        for (at, face, normal, light) in faces {
            // One cell deep: a plane's light at a face follows from its middle, a stair's does not.
            let edges = Vec3::splat(BLOCK) - normal.abs() * (BLOCK - 1.0);
            let block = (at / edges).floor().as_ivec3().to_array();
            blocks.entry((face, block)).or_default().push(Glow {
                at,
                seen_at: at,
                normal,
                light,
                area: 1.0,
            });
        }
        let whole = |faces: Vec<Glow>| {
            let count = faces.len() as f32;
            let middle = faces.iter().map(|g| g.at).sum::<Vec3>() / count;
            let off = |g: &Glow| g.at.distance_squared(middle);
            let nearest = faces.iter().copied();
            let nearest = nearest.min_by(|a, b| off(a).total_cmp(&off(b)))?;
            let light = [0, 1].map(|set| faces.iter().map(|g| g.light[set]).sum());
            let all = Glow {
                at: middle,
                light,
                area: count,
                ..nearest
            };
            Some((all, faces))
        };
        Self(blocks.into_values().filter_map(whole).collect())
    }

    /// The light on a face at `p`, of what `sees` finds nothing before on the way to it.
    pub(super) fn light(&self, p: Vec3, normal: Vec3, sees: impl Fn(Vec3) -> bool) -> [Vec3; 2] {
        let mut sum = [Vec3::ZERO; 2];
        let mut add = |glow: &Glow| {
            let share = glow.share(glow.at - p, normal);
            if share > 0.0 && sees(glow.seen_at - p) {
                for (sum, light) in sum.iter_mut().zip(glow.light) {
                    *sum += light * share;
                }
            }
        };
        for (all, faces) in &self.0 {
            let to = all.at - p;
            let ahead = normal.dot(to);
            // Behind the face, or looking away from it.
            if ahead < -BLOCK || all.normal.dot(to) >= 0.0 {
                continue;
            }
            // One that the plane of the face may cut is taken apart at any distance.
            if to.length_squared() > FAR * FAR && ahead > BLOCK {
                add(all);
            } else {
                faces.iter().for_each(&mut add);
            }
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Faces of a window in the plane z = 0 that looks along z.
    fn window(cells: &[(i32, i32)]) -> Vec<Vec3> {
        let middle = |&(x, y): &(i32, i32)| Vec3::new(x as f32 + 0.5, y as f32 + 0.5, 0.0);
        cells.iter().map(middle).collect()
    }

    fn glows(window: &[Vec3]) -> Glows {
        Glows::new((window.iter()).map(|&at| (at, 5, Vec3::Z, [Vec3::ONE; 2])))
    }

    /// Lambert's form factor of a unit square about `middle` in its plane, cut off at the horizon
    /// of `normal`.
    fn exact(p: Vec3, normal: Vec3, middle: Vec3) -> f32 {
        let corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
            .map(|(x, y)| (middle + Vec3::new(x, y, 0.0) - p).as_dvec3());
        let normal = normal.as_dvec3();
        let mut seen = Vec::new();
        for (i, a) in corners.into_iter().enumerate() {
            let b = corners[(i + 1) % 4];
            let (above_a, above_b) = (a.dot(normal), b.dot(normal));
            if above_a >= 0.0 {
                seen.push(a);
            }
            if (above_a >= 0.0) != (above_b >= 0.0) {
                seen.push(a + (b - a) * (above_a / (above_a - above_b)));
            }
        }
        let edges = (0..seen.len()).map(|i| {
            let (a, b) = (seen[i], seen[(i + 1) % seen.len()]);
            a.angle_between(b) * a.cross(b).normalize_or_zero().dot(normal)
        });
        (edges.sum::<f64>().abs() / std::f64::consts::TAU) as f32
    }

    const SIDES: [Vec3; 5] = [Vec3::NEG_Z, Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y];

    #[test]
    fn a_window_close_by_gives_nearly_the_exact_light() {
        let window = window(&[(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]);
        let glows = glows(&window);
        // Off by, over the light, up to 2 cells from the window, up to 4 and farther off.
        let mut worst = [(0.0, Vec3::ZERO, Vec3::ZERO); 3];
        for normal in SIDES {
            // The middles of faces that look along `normal`.
            let half = (Vec3::ONE - normal.abs()) * 0.5;
            for i in 0..23 * 23 * 13 {
                let cell = Vec3::new(
                    (i % 23 - 10) as f32,
                    (i / 23 % 23 - 10) as f32,
                    (i / (23 * 23)) as f32,
                );
                let p = cell + half;
                if p.z <= 0.0 {
                    continue;
                }
                let sum: f32 = window.iter().map(|&at| exact(p, normal, at)).sum();
                let light = glows.light(p, normal, |_| true)[0].x;
                // Too little to see, at the horizon of the face.
                if sum < 1.0e-4 {
                    assert!(light < 2.0e-4, "{normal} {p}: {light} for {sum}");
                    continue;
                }
                let near = window.iter().map(|at| at.distance(p));
                let near = near.fold(f32::INFINITY, f32::min);
                let far = usize::from(near > 2.0) + usize::from(near > 4.0);
                let off = (light / sum - 1.0).abs();
                if off > worst[far].0 {
                    worst[far] = (off, normal, p);
                }
            }
        }
        println!("GLOW near {worst:?}");
        for (worst, most) in worst.iter().zip([0.25, 0.15, 0.05]) {
            assert!(worst.0 < most, "{worst:?}");
        }
    }

    #[test]
    fn the_light_hardly_jumps_where_a_window_counts_as_one() {
        let whole: Vec<(i32, i32)> = (0..16).map(|i| (i % 4, i / 4)).collect();
        let corner = |&(x, y): &(i32, i32)| x == 0 || y == 0;
        let bent: Vec<_> = whole.iter().copied().filter(corner).collect();
        let row = [(0, 0), (1, 0), (2, 0), (3, 0)];
        let mut worst = (0.0, Vec3::ZERO, Vec3::ZERO);
        for window in [window(&whole), window(&bent), window(&row)] {
            let glows = glows(&window);
            assert_eq!(glows.0.len(), 1);
            let middle = glows.0[0].0.at;
            for normal in SIDES {
                for (round, up) in (0..72).flat_map(|r| (0..30).map(move |u| (r, u))) {
                    // Down to a grazing view of the window, half a cell over its plane.
                    let z = (0.5 + up as f32 * 0.5) / FAR;
                    let (sin, cos) = (round as f32 * PI / 36.0 + 0.01).sin_cos();
                    let flat = (1.0 - z * z).sqrt();
                    let out = Vec3::new(cos * flat, sin * flat, z);
                    let at = |way: f32| glows.light(middle + out * way, normal, |_| true)[0].x;
                    let (near, far) = (at(FAR - 1.0e-3), at(FAR + 1.0e-3));
                    if near < 1.0e-6 {
                        assert!(far < 1.0e-6, "{normal} {out}: {far}");
                        continue;
                    }
                    let step = (far / near - 1.0).abs();
                    if step > worst.0 {
                        worst = (step, normal, out);
                    }
                }
            }
        }
        println!("GLOW step {worst:?}");
        assert!(worst.0 < 0.1, "{worst:?}");
    }
}
