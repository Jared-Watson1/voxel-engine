//! The light straight from the hull's faces that glow, its windows and signs.

use std::collections::BTreeMap;
use std::f32::consts::PI;

use glam::Vec3;

/// Edge in cells of the blocks whose glowing faces count as one from far off.
const BLOCK: f32 = 4.0;
/// Cells from which on they do: a block is then seen under 14 degrees at the most.
const FAR: f32 = 16.0;

/// A glowing face, or those of a block that look the same way.
#[derive(Debug, Clone, Copy)]
struct Glow {
    /// Just before the face.
    at: Vec3,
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
            let block = (at / BLOCK).floor().as_ivec3().to_array();
            blocks.entry((face, block)).or_default().push(Glow {
                at,
                normal,
                light,
                area: 1.0,
            });
        }
        let whole = |faces: Vec<Glow>| {
            let count = faces.len() as f32;
            let middle = faces.iter().map(|g| g.at).sum::<Vec3>() / count;
            // From one of them, for the middle may lie in the hull.
            let off = |g: &Glow| g.at.distance_squared(middle);
            let nearest = faces.iter().copied();
            let nearest = nearest.min_by(|a, b| off(a).total_cmp(&off(b)))?;
            let light = [0, 1].map(|set| faces.iter().map(|g| g.light[set]).sum());
            let all = Glow {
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
            let to = glow.at - p;
            let share = glow.share(to, normal);
            if share > 0.0 && sees(to) {
                for (sum, light) in sum.iter_mut().zip(glow.light) {
                    *sum += light * share;
                }
            }
        };
        for (all, faces) in &self.0 {
            if all.at.distance_squared(p) > FAR * FAR {
                add(all);
            } else {
                faces.iter().for_each(&mut add);
            }
        }
        sum
    }
}
