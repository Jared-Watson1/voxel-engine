//! The ground as patches of triangles (D87), and the conversions to the physics library's own
//! math types, which come from another version of `glam`.

use std::collections::BTreeMap;

use glam::{DQuat, DVec3, Vec3};
use rapier3d_f64::geometry::{ColliderHandle, Ray, SharedShape, TriMesh, TriMeshFlags};
use rapier3d_f64::math;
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

    fn distance_to_bounds_m(&self, p: DVec3) -> f64 {
        (p - p.clamp(self.low_m, self.high_m)).length()
    }
}

/// Where a ray meets the ground.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Hit {
    pub distance_m: f64,
    /// Unit normal on the side the ray came from.
    pub normal: DVec3,
}

/// All patches with their colliders, in the order of their keys so that no result depends on
/// the order they arrived in.
#[derive(Default)]
pub(crate) struct Patches(BTreeMap<GroundKey, (Ground, ColliderHandle)>);

impl Patches {
    /// Puts a patch in and returns the one it replaces.
    pub fn insert(
        &mut self,
        key: GroundKey,
        ground: Ground,
        collider: ColliderHandle,
    ) -> Option<(Ground, ColliderHandle)> {
        self.0.insert(key, (ground, collider))
    }

    pub fn remove(&mut self, key: GroundKey) -> Option<(Ground, ColliderHandle)> {
        self.0.remove(&key)
    }

    /// The nearest hit of a ray with a unit direction.
    pub fn cast(&self, from_m: DVec3, direction: DVec3, length_m: f64) -> Option<Hit> {
        let mut nearest: Option<Hit> = None;
        let middle = from_m + direction * (0.5 * length_m);
        for (ground, _) in self.0.values() {
            if ground.distance_to_bounds_m(middle) > 0.5 * length_m {
                continue;
            }
            let reach = nearest.map_or(length_m, |h| h.distance_m);
            let ray = Ray::new(to_lib(from_m - ground.origin_m), to_lib(direction));
            if let Some(hit) = ground
                .shape
                .cast_local_ray_and_get_normal(&ray, reach, false)
            {
                let normal = from_lib(hit.normal);
                nearest = Some(Hit {
                    distance_m: hit.time_of_impact,
                    normal: if normal.dot(direction) > 0.0 {
                        -normal
                    } else {
                        normal
                    },
                });
            }
        }
        nearest
    }
}

impl Ground {
    /// Whether the patch comes within `radius_m` of `centre_m`.
    pub(crate) fn is_near(&self, centre_m: DVec3, radius_m: f64) -> bool {
        self.distance_to_bounds_m(centre_m) <= radius_m
    }
}
