use glam::{DQuat, DVec3};

use crate::frame::Frame;

/// Where a rigid local frame lies in an outer one (D4, D75): a ship on a planet, or a docked ship
/// in the frame of the ship that holds it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    /// The outer frame.
    pub frame: Frame,
    /// The local origin in the outer frame.
    pub position_m: DVec3,
    /// Turns local axes into outer ones; a unit quaternion.
    pub orientation: DQuat,
}

impl Pose {
    /// A pose in the body fixed frame.
    pub const fn body_fixed(position_m: DVec3, orientation: DQuat) -> Self {
        Self {
            frame: Frame::BodyFixed,
            position_m,
            orientation,
        }
    }

    /// A local point in the outer frame.
    pub fn point_out(&self, local_m: DVec3) -> DVec3 {
        self.position_m + self.orientation * local_m
    }

    /// An outer point in the local frame.
    pub fn point_in(&self, outer_m: DVec3) -> DVec3 {
        self.orientation.inverse() * (outer_m - self.position_m)
    }

    /// A local direction in the outer frame.
    pub fn dir_out(&self, local: DVec3) -> DVec3 {
        self.orientation * local
    }

    /// An outer direction in the local frame.
    pub fn dir_in(&self, outer: DVec3) -> DVec3 {
        self.orientation.inverse() * outer
    }

    /// The pose a share `t` of the way to `next`, for drawing between two fixed steps (rule 8).
    pub fn between(&self, next: &Self, t: f64) -> Self {
        debug_assert_eq!(self.frame, next.frame);
        Self {
            frame: next.frame,
            position_m: self.position_m.lerp(next.position_m, t),
            orientation: self.orientation.slerp(next.orientation, t),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose() -> Pose {
        Pose::body_fixed(
            DVec3::new(2.0e5, -1.5e5, 1.7e5),
            DQuat::from_euler(glam::EulerRot::YXZ, 0.7, -0.3, 1.1),
        )
    }

    #[test]
    fn a_point_survives_the_way_out_and_back() {
        let local = DVec3::new(1.25, -0.5, 8.0);
        let back = pose().point_in(pose().point_out(local));
        assert!((back - local).length() < 1.0e-9, "{back}");
        let dir = pose().dir_in(pose().dir_out(DVec3::NEG_Z));
        assert!((dir - DVec3::NEG_Z).length() < 1.0e-12);
    }

    #[test]
    fn between_reaches_both_ends() {
        let a = pose();
        let mut b = a;
        b.position_m += DVec3::X * 2.0;
        b.orientation = DQuat::from_rotation_y(0.1) * a.orientation;
        assert!((a.between(&b, 0.5).position_m - a.position_m - DVec3::X).length() < 1.0e-9);
        assert!(a.between(&b, 1.0).orientation.angle_between(b.orientation) < 1.0e-7);
        assert!(a.between(&b, 0.0).orientation.angle_between(a.orientation) < 1.0e-7);
    }
}
