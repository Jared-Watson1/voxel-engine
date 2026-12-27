//! What of a ship and its shadow a frame can show, by its sphere.

use glam::{Vec3, Vec4};

use crate::PlanetView;

/// Width over distance under which a ship is not drawn: half a pixel at 1080 rows and 60 degrees.
const LEAST_WIDTH_RAD: f32 = 0.5e-3;
/// Width over distance under which a ship is plain: sixteen pixels. Of a plain ship only the solid
/// outside is drawn, without its own light, its panes and its rooms.
const LEAST_DETAIL_RAD: f32 = 16.0e-3;
/// From there to this width, 32 pixels, its own light, its panes and its shadow on itself come in.
const FULL_DETAIL_RAD: f32 = 32.0e-3;
/// The same as the first for its shadow: two pixels.
const LEAST_SHADOW_RAD: f32 = 2.0e-3;
/// Share of the way of its shadow's end over which the shadow of a plain ship comes in as the sphere
/// under all ground gets near.
const GROUND_BAND: f32 = 0.1;
/// Diameters behind a ship to which its shadow reaches, `SHIP_SHADOW_REACH` of
/// `shadow_sample.wgsl`.
const SHADOW_REACH: f32 = 107.0;

/// The view of a frame, camera relative.
pub(super) struct Sight {
    /// [`crate::frustum_planes`].
    pub planes: [[f32; 4]; 6],
    pub planet: PlanetView,
}

impl Sight {
    /// Whether the sphere can show.
    pub(super) fn sees(&self, centre: Vec3, radius_m: f32) -> bool {
        self.meets(centre, centre, radius_m, LEAST_WIDTH_RAD)
    }

    /// Whether the sphere, `distance` from the camera to its surface, is too small for detail.
    pub(super) fn is_plain(distance: f32, radius_m: f32) -> bool {
        2.0 * radius_m < LEAST_DETAIL_RAD * distance
    }

    /// Share of its own light and its panes that a ship shows, 0 as long as it is plain: whole
    /// lamps and windows would come up in one frame.
    pub(super) fn detail(distance: f32, radius_m: f32) -> f32 {
        let width_rad = 2.0 * radius_m / distance.max(radius_m);
        let t = (width_rad - LEAST_DETAIL_RAD) / (FULL_DETAIL_RAD - LEAST_DETAIL_RAD);
        let t = t.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// Strength of the shadow the sphere throws away from the unit direction `light`, on the ship
    /// itself and on what lies behind it, 0 where it cannot show. It comes in with
    /// [`Sight::detail`], on the ship and on the ground under it alike: that of a landed ship too
    /// is gone where the ship is plain. Only a shadow long enough to get to the sphere under all
    /// ground, a large ship's, is whole from farther away.
    pub(super) fn shadow(&self, centre: Vec3, radius_m: f32, light: Vec3) -> f32 {
        // The ground ends it, for certain where all of the bar is in the sphere under all ground.
        let from = centre - self.planet.centre_m;
        let fall = from.dot(light);
        let end = (self.planet.occluder_radius_m - radius_m).max(0.0);
        let over = from.length_squared() - end * end;
        let under = fall * fall - over;
        let most = 2.0 * SHADOW_REACH * radius_m;
        let mut length = most;
        let mut on_ground = if over <= 0.0 { 1.0 } else { 0.0 };
        if fall > 0.0 && over > 0.0 && under > 0.0 {
            let way = fall - under.sqrt();
            on_ground = ((most - way) / (GROUND_BAND * most)).clamp(0.0, 1.0);
            length = most.min(way);
        }
        let distance = (centre.length() - radius_m).max(0.0);
        let strength = Self::detail(distance, radius_m).max(on_ground);
        if strength > 0.0 && self.meets(centre, centre - light * length, radius_m, LEAST_SHADOW_RAD)
        {
            strength
        } else {
            0.0
        }
    }

    /// Whether the round bar from `a` to `b` meets the view, stands before the planet and is wider
    /// than `least_rad`. Errs towards yes.
    fn meets(&self, a: Vec3, b: Vec3, radius_m: f32, least_rad: f32) -> bool {
        let inside = self.planes.iter().all(|&plane| {
            let plane = Vec4::from(plane);
            plane.dot(a.extend(1.0)).max(plane.dot(b.extend(1.0))) >= -radius_m
        });
        let along = b - a;
        let share = if along == Vec3::ZERO {
            0.0
        } else {
            (-a.dot(along) / along.length_squared()).clamp(0.0, 1.0)
        };
        let nearest = (a + share * along).length();
        let distance = (nearest - radius_m).max(0.0);
        // Way to the horizon from a point: beyond the camera's and its own nothing of it shows.
        let r = self.planet.occluder_radius_m;
        let horizon = |p: Vec3, more: f32| {
            let height = (p - self.planet.centre_m).length() + more - r;
            (height * (height + 2.0 * r)).max(0.0).sqrt()
        };
        let far = horizon(Vec3::ZERO, 0.0) + horizon(a, radius_m).max(horizon(b, radius_m));
        inside && distance <= far && 2.0 * radius_m >= least_rad * distance
    }
}
