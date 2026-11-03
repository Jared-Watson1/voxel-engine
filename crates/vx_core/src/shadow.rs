//! Cascade fitting for the sun's shadow maps (D37). The fit runs in f64 in the planet's body
//! fixed axes: each cascade keeps its anchor there and moves it by whole texels in the current
//! light basis only when its slice nears the edge of the bounding sphere, so the light's turn
//! with the planet pivots at the cascade and a camera translation never shifts texels. The
//! renderer receives camera relative matrices from [`cascade_view_proj`] (D4).
//!
//! Light space: right handed, `u` and `v` across the light and `w` towards it (`u x v = w`);
//! orthographic, depth 0 at the near plane on the light's side of the bounding sphere to 1 at
//! the far plane, stored in `Depth16Unorm` and compared with `LessEqual` (not reverse-Z).
//!
//! Interface commit: [`fit_cascades`] is a stub that returns a plan rendering nothing; workstream
//! S fills it.

use glam::{DMat4, DVec3, DVec4, Mat4};

use crate::config::LightingParams;

/// Most cascades the renderer supports, the top of `LightingParams::SHADOW_CASCADES_RANGE`.
pub const MAX_CASCADES: usize = 4;

/// Placement of one shadow map layer, in f64 body fixed axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerState {
    /// Centre of the layer's bounding sphere relative to the planet centre. Moves by whole
    /// texels in the light basis (D37).
    pub anchor_m: DVec3,
    /// The light basis `[u, v, w]`: unit, right handed, `w` towards the light.
    pub basis: [DVec3; 3],
    /// Radius of the bounding sphere: half the map's width and half its depth range.
    pub radius_m: f64,
    /// Width of one texel, `2 radius / shadow_map_size`.
    pub texel_m: f64,
    /// Frame the layer was last completed in, `None` before its first render.
    pub rendered_frame: Option<u64>,
}

impl Default for LayerState {
    fn default() -> Self {
        Self {
            anchor_m: DVec3::ZERO,
            basis: [DVec3::X, DVec3::Y, DVec3::Z],
            radius_m: 0.0,
            texel_m: 0.0,
            rendered_frame: None,
        }
    }
}

/// One cascade between frames.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CascadeState {
    /// The layer the lighting reads, with the placement it was rendered with.
    pub front: LayerState,
    /// The far cascade's back layer, filled by slot parity over two frames with one anchor and
    /// one basis for both halves and swapped with the front when complete; `None` for the other
    /// cascades.
    pub back: Option<LayerState>,
}

/// What the fit needs from one frame, in f64 body fixed axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CascadeInputs {
    /// Camera position relative to the planet centre.
    pub camera_m: DVec3,
    /// Unit view direction.
    pub forward: DVec3,
    /// Tangent of half the vertical field of view.
    pub tan_half_fov_y: f64,
    /// Width over height of the view.
    pub aspect: f64,
    /// Unit direction towards the shadow light (the sun, or the moon at night, D43).
    pub light_direction: DVec3,
    /// Height of the camera above the ground beneath it, for the split factors and the fade.
    pub height_above_ground_m: f64,
    /// Frame counter, for the cascades that render every second frame.
    pub frame: u64,
}

/// Which chunk slots a cascade pass draws (D37): all of them, or the even or odd half of the
/// far cascade's back layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotHalf {
    /// Every visible caster.
    All,
    /// Casters in even chunk slots.
    Even,
    /// Casters in odd chunk slots.
    Odd,
}

/// The layer of a cascade a pass renders into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CascadeLayer {
    /// The layer the lighting reads.
    Front,
    /// The far cascade's back layer.
    Back,
}

/// One cascade's render in this frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedRender {
    /// The layer the pass writes.
    pub layer: CascadeLayer,
    /// The chunk slots it draws.
    pub half: SlotHalf,
}

/// One cascade of a frame's plan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlannedCascade {
    /// Far end of the cascade's split, metres from the camera.
    pub split_far_m: f64,
    /// The render this frame, `None` when the cascade keeps its maps.
    pub render: Option<PlannedRender>,
}

/// What renders this frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CascadePlan {
    /// Cascades in use, 0 with shadows off or faded out.
    pub count: usize,
    /// Shadow strength from 1 to 0 as the camera rises through `shadow_fade_m`.
    pub fade: f64,
    /// Per cascade; the entries from `count` on are unused.
    pub cascades: [PlannedCascade; MAX_CASCADES],
}

impl CascadePlan {
    /// No cascades and nothing to render.
    pub const NONE: Self = Self {
        count: 0,
        fade: 0.0,
        cascades: [PlannedCascade {
            split_far_m: 0.0,
            render: None,
        }; MAX_CASCADES],
    };
}

/// Fits the cascades for one frame: the splits from `params` and the height above the ground,
/// a bounding sphere per slice, anchors moved by whole texels, and which layers render this
/// frame (cascade 0 every frame, cascade 1 every second frame, the far cascade's back layer by
/// halves on the others). `states` holds one entry per cascade and keeps them between frames.
///
/// Interface commit: a stub (todo, workstream S) that leaves `states` unchanged and returns
/// [`CascadePlan::NONE`].
pub fn fit_cascades(
    inputs: &CascadeInputs,
    params: &LightingParams,
    states: &mut [CascadeState],
) -> CascadePlan {
    let _ = (inputs, params, states);
    CascadePlan::NONE
}

/// The camera relative light view projection of `layer` for a camera at `camera_m` (relative
/// to the planet centre, body fixed axes): a camera relative point `p` maps to
/// `x = (p - c).u / r`, `y = (p - c).v / r` and depth `(r - (p - c).w) / 2r` with `c` the
/// anchor relative to the camera, so the anchor lies at the centre of the map at depth 0.5 and
/// the light's side of the sphere at depth 0. Formed in f64 and rounded once.
pub fn cascade_view_proj(layer: &LayerState, camera_m: DVec3) -> Mat4 {
    let [u, v, w] = layer.basis;
    let r = layer.radius_m.max(f64::MIN_POSITIVE);
    let c = layer.anchor_m - camera_m;
    let rows = [
        (u / r).extend(-c.dot(u) / r),
        (v / r).extend(-c.dot(v) / r),
        (-w / (2.0 * r)).extend(0.5 + c.dot(w) / (2.0 * r)),
        DVec4::W,
    ];
    DMat4::from_cols(rows[0], rows[1], rows[2], rows[3])
        .transpose()
        .as_mat4()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn layer() -> LayerState {
        let w = DVec3::new(0.3, 0.8, 0.5).normalize();
        let u = w.any_orthonormal_vector();
        let v = w.cross(u);
        LayerState {
            anchor_m: DVec3::new(1.0e3, 6.0e5, -2.0e3),
            basis: [u, v, w],
            radius_m: 22.0,
            texel_m: 44.0 / 2048.0,
            rendered_frame: Some(7),
        }
    }

    #[test]
    fn the_light_matrix_maps_the_sphere_to_the_unit_box() {
        let layer = layer();
        let [u, v, w] = layer.basis;
        assert!((u.cross(v) - w).length() < 1.0e-12, "right handed basis");
        let camera = layer.anchor_m + DVec3::new(5.0, -3.0, 2.0);
        let m = cascade_view_proj(&layer, camera);
        let project = |p_m: DVec3| {
            let clip = m * (p_m - camera).as_vec3().extend(1.0);
            clip.truncate() / clip.w
        };
        let close = |a: Vec3, b: Vec3| (a - b).length() < 1.0e-4;
        let r = layer.radius_m;
        assert!(close(project(layer.anchor_m), Vec3::new(0.0, 0.0, 0.5)));
        assert!(close(
            project(layer.anchor_m + w * r),
            Vec3::new(0.0, 0.0, 0.0)
        ));
        assert!(close(
            project(layer.anchor_m - w * r),
            Vec3::new(0.0, 0.0, 1.0)
        ));
        assert!(close(
            project(layer.anchor_m + u * r),
            Vec3::new(1.0, 0.0, 0.5)
        ));
        assert!(close(
            project(layer.anchor_m - v * r),
            Vec3::new(0.0, -1.0, 0.5)
        ));
    }

    #[test]
    #[ignore = "needs the cascade fit of workstream S (D37)"]
    fn the_fit_keeps_its_radius_under_camera_rotation() {
        let params = LightingParams::default();
        let mut states = [CascadeState::default(); 3];
        let mut radii = Vec::new();
        for frame in 0..60u64 {
            let angle = frame as f64 * 0.05;
            let inputs = CascadeInputs {
                camera_m: DVec3::new(0.0, 600_001.7, 0.0),
                forward: DVec3::new(angle.cos(), 0.0, angle.sin()),
                tan_half_fov_y: 0.577,
                aspect: 16.0 / 9.0,
                light_direction: DVec3::new(0.3, 0.8, 0.5).normalize(),
                height_above_ground_m: 1.7,
                frame,
            };
            let plan = fit_cascades(&inputs, &params, &mut states);
            assert_eq!(plan.count, 3);
            radii.push(states.map(|s| s.front.radius_m));
        }
        assert!(radii.windows(2).all(|w| w[0] == w[1]), "{radii:?}");
    }
}
