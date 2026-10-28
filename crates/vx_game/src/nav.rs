//! Navigation on the planet (M2.5): the compass frame at a point, headings and bearings,
//! distances along the surface, waypoints, and the projection of body fixed points on the screen
//! for markers. Pure functions; the HUD draws what they return.

use glam::{DVec3, Mat4, Vec2, Vec4};
use vx_core::WorldPos;

/// Off screen markers sit this fraction of the half extent from the centre.
const EDGE_FRACTION: f32 = 0.92;

/// A named position. The frame travels with the position so M6 can add orbital and system
/// waypoints to the same list.
#[derive(Debug, Clone, PartialEq)]
pub struct Waypoint {
    pub name: String,
    pub position: WorldPos,
}

#[derive(Debug, Default, Clone)]
pub struct Waypoints {
    list: Vec<Waypoint>,
    active: Option<usize>,
    dropped: u32,
}

impl Waypoints {
    /// Adds a waypoint and makes it the active one.
    pub fn add(&mut self, name: impl Into<String>, position: WorldPos) {
        self.list.push(Waypoint {
            name: name.into(),
            position,
        });
        self.active = Some(self.list.len() - 1);
    }

    /// Adds a numbered waypoint.
    pub fn drop_at(&mut self, position: WorldPos) {
        self.dropped += 1;
        self.add(format!("WP {}", self.dropped), position);
    }

    pub fn cycle(&mut self) {
        if self.list.is_empty() {
            self.active = None;
        } else {
            self.active = Some(self.active.map_or(0, |i| (i + 1) % self.list.len()));
        }
    }

    pub fn remove_active(&mut self) {
        if let Some(i) = self.active {
            self.list.remove(i);
            self.active = if self.list.is_empty() {
                None
            } else {
                Some(i.min(self.list.len() - 1))
            };
        }
    }

    pub fn active(&self) -> Option<usize> {
        self.active
    }

    pub fn iter(&self) -> impl Iterator<Item = &Waypoint> {
        self.list.iter()
    }

    pub fn len(&self) -> usize {
        self.list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// North and east at `position`: north is the body's +Y pole projected on the tangent plane,
/// east is north turned a quarter turn clockwise seen from above (towards -Z on the prime
/// meridian, vx_universe's convention). At the poles the +X axis stands in for north.
pub fn compass_axes(position: DVec3) -> (DVec3, DVec3) {
    let up = position.normalize_or(DVec3::Y);
    let north = DVec3::Y - up * up.y;
    let north = north.normalize_or({
        let x = DVec3::X - up * up.x;
        x.normalize_or(DVec3::Z)
    });
    (north, north.cross(up))
}

/// Heading of `direction` at `position` in degrees clockwise from north: 0 north, 90 east.
pub fn heading_deg(position: DVec3, direction: DVec3) -> f64 {
    let (north, east) = compass_axes(position);
    direction
        .dot(east)
        .atan2(direction.dot(north))
        .to_degrees()
        .rem_euclid(360.0)
}

/// Bearing from `from` to `to` in degrees clockwise from north.
pub fn bearing_deg(from: DVec3, to: DVec3) -> f64 {
    heading_deg(from, to - from)
}

/// Shortest signed turn from `from_deg` to `to_deg`, in -180 to 180.
pub fn turn_deg(from_deg: f64, to_deg: f64) -> f64 {
    (to_deg - from_deg + 180.0).rem_euclid(360.0) - 180.0
}

/// Distance along the surface at `radius_m` between two body fixed points.
pub fn surface_distance_m(a: DVec3, b: DVec3, radius_m: f64) -> f64 {
    radius_m * a.cross(b).length().atan2(a.dot(b))
}

/// A marker's place on the screen in physical pixels from the top left.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Marker {
    OnScreen {
        x_px: f32,
        y_px: f32,
    },
    /// Clamped to the screen edge; `angle_rad` points from the centre towards the target with
    /// x right and y down.
    OffScreen {
        x_px: f32,
        y_px: f32,
        angle_rad: f32,
    },
}

/// Projects a body fixed point through the camera relative view projection (D4). A point behind
/// the camera lands on the edge in the direction it lies.
pub fn project(
    view_proj: Mat4,
    camera_m: DVec3,
    point_m: DVec3,
    width_px: u32,
    height_px: u32,
) -> Marker {
    let rel = (point_m - camera_m).as_vec3();
    let clip = view_proj * Vec4::new(rel.x, rel.y, rel.z, 1.0);
    let (w, h) = (width_px as f32, height_px as f32);
    let to_px = |ndc: Vec2| ((ndc.x * 0.5 + 0.5) * w, (0.5 - ndc.y * 0.5) * h);
    if clip.w > 0.0 {
        let ndc = Vec2::new(clip.x, clip.y) / clip.w;
        if ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0 {
            let (x_px, y_px) = to_px(ndc);
            return Marker::OnScreen { x_px, y_px };
        }
        return edge(ndc, to_px);
    }
    // Behind the camera: the clip x and y do not depend on depth, so they still point where the
    // target lies on screen; only the division by w would flip them.
    let dir = Vec2::new(clip.x, clip.y);
    let dir = if dir.length_squared() > 0.0 {
        dir
    } else {
        Vec2::NEG_Y
    };
    edge(dir, to_px)
}

fn edge(dir: Vec2, to_px: impl Fn(Vec2) -> (f32, f32)) -> Marker {
    let scale = dir.x.abs().max(dir.y.abs()).max(f32::EPSILON);
    let ndc = dir / scale * EDGE_FRACTION;
    let (x_px, y_px) = to_px(ndc);
    Marker::OffScreen {
        x_px,
        y_px,
        angle_rad: (-ndc.y).atan2(ndc.x),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vx_core::Projection;

    const R: f64 = 10_000.0;

    #[test]
    fn compass_on_the_equator_and_at_the_pole() {
        let (north, east) = compass_axes(DVec3::X * R);
        assert!((north - DVec3::Y).length() < 1.0e-12);
        assert!((east - DVec3::NEG_Z).length() < 1.0e-12);
        let (north, east) = compass_axes(DVec3::Y * R);
        assert!((north - DVec3::X).length() < 1.0e-12);
        assert!(east.dot(DVec3::Y).abs() < 1.0e-12 && east.length() > 0.999);
    }

    #[test]
    fn headings_and_bearings_turn_clockwise_from_north() {
        let p = DVec3::X * R;
        assert!((heading_deg(p, DVec3::Y) - 0.0).abs() < 1.0e-9);
        assert!((heading_deg(p, DVec3::NEG_Z) - 90.0).abs() < 1.0e-9);
        assert!((heading_deg(p, DVec3::NEG_Y) - 180.0).abs() < 1.0e-9);
        assert!((heading_deg(p, DVec3::Z) - 270.0).abs() < 1.0e-9);
        let target = DVec3::new(R, 100.0, -100.0);
        assert!((bearing_deg(p, target) - 45.0).abs() < 1.0e-9);
        assert!((turn_deg(350.0, 10.0) - 20.0).abs() < 1.0e-12);
        assert!((turn_deg(10.0, 350.0) + 20.0).abs() < 1.0e-12);
    }

    #[test]
    fn surface_distance_is_the_arc() {
        let a = DVec3::X * R;
        let b = DVec3::new(1.0, 1.0, 0.0).normalize() * (R + 50.0);
        let d = surface_distance_m(a, b, R);
        assert!((d - R * std::f64::consts::FRAC_PI_4).abs() < 1.0e-6);
        assert!(surface_distance_m(a, a, R).abs() < 1.0e-9);
    }

    #[test]
    fn markers_land_on_screen_or_on_the_edge() {
        let projection = Projection {
            fov_y_rad: std::f32::consts::FRAC_PI_3,
            aspect: 16.0 / 9.0,
            near_m: 0.05,
        };
        // The camera at the origin of the render frame looking down -Z (no rotation).
        let view_proj = projection.matrix();
        let camera = DVec3::ZERO;
        match project(view_proj, camera, DVec3::new(0.0, 0.0, -10.0), 1920, 1080) {
            Marker::OnScreen { x_px, y_px } => {
                assert!((x_px - 960.0).abs() < 1.0e-3 && (y_px - 540.0).abs() < 1.0e-3);
            }
            m => panic!("centre marker off screen: {m:?}"),
        }
        match project(view_proj, camera, DVec3::new(2.0, 1.0, -10.0), 1920, 1080) {
            Marker::OnScreen { x_px, y_px } => assert!(x_px > 960.0 && y_px < 540.0),
            m => panic!("{m:?}"),
        }
        match project(view_proj, camera, DVec3::new(100.0, 0.0, -1.0), 1920, 1080) {
            Marker::OffScreen {
                x_px, angle_rad, ..
            } => {
                assert!(x_px > 1800.0 && angle_rad.abs() < 1.0e-3);
            }
            m => panic!("{m:?}"),
        }
        match project(view_proj, camera, DVec3::new(0.0, 0.0, 10.0), 1920, 1080) {
            Marker::OffScreen { y_px, .. } => assert!(y_px > 1000.0),
            m => panic!("behind the camera should be on the bottom edge: {m:?}"),
        }
        match project(view_proj, camera, DVec3::new(5.0, 2.0, 1.0), 1920, 1080) {
            Marker::OffScreen {
                x_px,
                y_px,
                angle_rad,
            } => {
                assert!(
                    x_px > 1800.0 && y_px < 540.0,
                    "behind and right: {x_px}, {y_px}"
                );
                assert!(angle_rad < 0.0 && angle_rad > -std::f32::consts::FRAC_PI_2);
            }
            m => panic!("behind and to the right should be on the right edge: {m:?}"),
        }
    }

    #[test]
    fn waypoints_cycle_and_remove() {
        let mut w = Waypoints::default();
        assert_eq!(w.active(), None);
        w.add("Start", WorldPos::body_fixed(DVec3::X));
        w.drop_at(WorldPos::body_fixed(DVec3::Y));
        w.drop_at(WorldPos::body_fixed(DVec3::Z));
        assert_eq!(w.active(), Some(2));
        assert_eq!(w.iter().nth(2).map(|p| p.name.as_str()), Some("WP 2"));
        w.cycle();
        assert_eq!(w.active(), Some(0));
        w.remove_active();
        assert_eq!((w.len(), w.active()), (2, Some(0)));
        w.remove_active();
        w.remove_active();
        assert_eq!((w.len(), w.active()), (0, None));
        w.cycle();
        assert_eq!(w.active(), None);
    }
}
