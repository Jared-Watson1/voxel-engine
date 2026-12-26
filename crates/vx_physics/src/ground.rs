//! The ground as patches of triangles (D87), and the conversions to the physics library's own
//! math types, which come from another version of `glam`.

use std::collections::BTreeMap;

use glam::{DQuat, DVec3, Vec3};
use rapier3d_f64::geometry::{ColliderHandle, FeatureId, Ray, SharedShape, TriMesh, TriMeshFlags};
use rapier3d_f64::math;
use rapier3d_f64::na::ComplexField;
use vx_core::Pose;

use crate::GroundKey;

/// Twice the area under which a triangle is left out: it has no usable normal.
const MIN_DOUBLE_AREA_M2: f32 = 1.0e-8;

pub(crate) fn to_lib(v: DVec3) -> math::Vector {
    math::Vector::from_array(v.to_array())
}

pub(crate) fn from_lib(v: math::Vector) -> DVec3 {
    DVec3::from_array(v.to_array())
}

pub(crate) fn pose_to_lib(pose: &Pose) -> math::Pose {
    let q = pose.orientation;
    math::Pose::from_parts(
        to_lib(pose.position_m),
        math::Rotation::from_xyzw(q.x, q.y, q.z, q.w),
    )
}

pub(crate) fn rotation_from_lib(q: math::Rotation) -> DQuat {
    DQuat::from_xyzw(q.x, q.y, q.z, q.w)
}

/// Sine and cosine with the same bits on every machine, unlike those of the standard library:
/// the physics library's own, which `enhanced-determinism` keeps in software.
pub(crate) fn sin_cos(angle_rad: f64) -> (f64, f64) {
    ComplexField::sin_cos(angle_rad)
}

/// A turn about a unit axis, with [`sin_cos`].
pub(crate) fn turn_about(axis: DVec3, angle_rad: f64) -> DQuat {
    let (sin, cos) = sin_cos(0.5 * angle_rad);
    let v = axis * sin;
    DQuat::from_xyzw(v.x, v.y, v.z, cos)
}

/// The collision mesh of one patch of ground. Building it is work for a job; handing it to
/// [`Physics::set_ground`](crate::Physics::set_ground) is cheap.
#[derive(Clone)]
pub struct Ground {
    pub(crate) origin_m: DVec3,
    pub(crate) shape: SharedShape,
    low_m: DVec3,
    high_m: DVec3,
}

impl Ground {
    /// Builds the patch from vertices around `origin_m`. Triangles wind counterclockwise seen
    /// from the air: the ground pushes only to that side. `None` when no triangle is left.
    pub fn build(origin_m: DVec3, vertices_m: &[Vec3], triangles: &[[u32; 3]]) -> Option<Self> {
        let usable = |t: &&[u32; 3]| {
            let [Some(a), Some(b), Some(c)] = t.map(|i| vertices_m.get(i as usize)) else {
                return false;
            };
            // A comparison with NaN is false, which drops the triangle.
            (*b - *a).cross(*c - *a).length() > MIN_DOUBLE_AREA_M2
        };
        let kept: Vec<[u32; 3]> = triangles.iter().filter(usable).copied().collect();
        if kept.is_empty() {
            return None;
        }
        let vertices = vertices_m.iter().map(|v| to_lib(v.as_dvec3())).collect();
        // Without the flag a hull that slides over flat ground trips on the edges inside it.
        let mesh = TriMesh::with_flags(vertices, kept, TriMeshFlags::FIX_INTERNAL_EDGES).ok()?;
        let bounds = mesh.local_aabb();
        Some(Self {
            origin_m,
            low_m: origin_m + from_lib(bounds.mins),
            high_m: origin_m + from_lib(bounds.maxs),
            shape: SharedShape::new(mesh),
        })
    }

    pub(crate) fn bounds(&self) -> Bounds {
        Bounds {
            low_m: self.low_m,
            high_m: self.high_m,
        }
    }

    /// The outward normal of a triangle that a ray hit, `None` if it was hit from behind.
    fn front_normal(&self, feature: FeatureId, direction: DVec3) -> Option<DVec3> {
        let mesh = self.shape.as_trimesh()?;
        let FeatureId::Face(face) = feature else {
            return None;
        };
        // The library counts a face hit from behind on from the number of triangles.
        let normal = from_lib(mesh.triangle_normal(face % mesh.num_triangles() as u32)?);
        (normal.dot(direction) < 0.0).then_some(normal)
    }
}

/// The box around a patch in the outer frame.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Bounds {
    low_m: DVec3,
    high_m: DVec3,
}

impl Bounds {
    pub fn distance_m(&self, p: DVec3) -> f64 {
        (p - p.clamp(self.low_m, self.high_m)).length()
    }
}

/// Where a ray meets the ground.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Hit {
    pub distance_m: f64,
    /// Unit normal out of the ground.
    pub normal: DVec3,
}

/// A patch, with its collider while a moving ship is near.
pub(crate) struct Patch {
    pub ground: Ground,
    pub collider: Option<ColliderHandle>,
}

/// All patches in the order of their keys. The library gets a patch only when a ship comes near:
/// so its inner order, and with it every bit of a contact, follows from the ways of the ships and
/// not from the order in which jobs brought the ground.
#[derive(Default)]
pub(crate) struct Patches(BTreeMap<GroundKey, Patch>);

impl Patches {
    pub fn insert(&mut self, key: GroundKey, ground: Ground) {
        let patch = Patch {
            ground,
            collider: None,
        };
        self.0.insert(key, patch);
    }

    pub fn remove(&mut self, key: GroundKey) -> Option<Patch> {
        self.0.remove(&key)
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut Patch> {
        self.0.values_mut()
    }

    /// The nearest hit of a ray with a unit direction. `None` also when that is the back of a
    /// triangle: the ray then starts inside the ground.
    pub fn cast(&self, from_m: DVec3, direction: DVec3, length_m: f64) -> Option<Hit> {
        let mut nearest: Option<(f64, Option<DVec3>)> = None;
        let middle = from_m + direction * (0.5 * length_m);
        for Patch { ground, .. } in self.0.values() {
            if ground.bounds().distance_m(middle) > 0.5 * length_m {
                continue;
            }
            let reach = nearest.map_or(length_m, |h| h.0);
            let ray = Ray::new(to_lib(from_m - ground.origin_m), to_lib(direction));
            if let Some(hit) = ground
                .shape
                .cast_local_ray_and_get_normal(&ray, reach, false)
            {
                let normal = ground.front_normal(hit.feature, direction);
                nearest = Some((hit.time_of_impact, normal));
            }
        }
        let (distance_m, normal) = nearest?;
        normal.map(|normal| Hit { distance_m, normal })
    }
}
