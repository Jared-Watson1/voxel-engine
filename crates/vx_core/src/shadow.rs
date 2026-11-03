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
//! Splits: each of `shadow_splits_m` raised to `factor * height_above_ground`, capped at
//! `shadow_distance_max_m`; a fourth cascade ends at the cap. The lookup picks a cascade by the
//! distance from the camera, so cascade `i` must hold every point of the view frustum closer
//! than its split. Spheres, after the bounding spheres of Valient 2008 ("Stable rendering of
//! cascaded shadow maps", ShaderX6, as summarised by MJP, "A Sampling of Shadow Techniques",
//! 2013, <https://therealmjp.github.io/posts/shadow-maps/>), whose radius no camera turn changes:
//! the smallest sphere holding the cone of the frustum's half diagonal angle cut at the split
//! (0.76 of the split at a 60 degree 16:9 view, against 1.18 for the depth slice), except for
//! the far cascade, which refreshes over [`FAR_PARTS`] frames and so takes the sphere of the
//! split's radius about the camera: a turn never moves it, only a translation does. Radii come
//! from a ladder of [`RADIUS_STEP`] with hysteresis, so a slowly changing height above the
//! ground changes a cascade's texel size in rare steps rather than every frame.
//!
//! Schedule (D37 as revised at workstream S's gate, 2026-11-03: the depth only redraw measured
//! 1.35 ms per million triangles, twice the estimate): cascade 0 every frame; the middle
//! cascades whole every second frame (cascade 1 on even frames, cascade 2 of four on odd ones);
//! the far cascade into its back layer in [`FAR_PARTS`] parts by chunk slot residue, one part
//! per frame with one anchor and one basis for all parts, swapped with the front when the last
//! part is in. A layer never rendered renders whole into its front first, so the lighting never
//! reads an empty layer. A layer placed for a light more than [`MAX_LIGHT_TURN_RAD`] from the
//! current one is forgotten the same way: a switch from the sun to the moon that time warp
//! carries past the frames without a shadow light never reads the other light's map, and the far
//! cascade lags a light turning fast under warp by at most that angle.

use glam::{DMat4, DVec3, DVec4, Mat4};

use crate::config::LightingParams;

/// Most cascades the renderer supports, the top of `LightingParams::SHADOW_CASCADES_RANGE`.
pub const MAX_CASCADES: usize = 4;
/// Frames the far cascade's back layer is drawn over, one slot residue class per frame.
pub const FAR_PARTS: u32 = 8;
/// Share of each split over which the lookup blends into the next cascade (D37); every cascade's
/// sphere holds the whole view up to its split, so the band needs no extra room.
pub const BLEND_BAND: f64 = 0.1;
/// Largest angle in radians (2 degrees) between the light a layer was placed for and the current
/// light before the layer is forgotten: a front renders whole again, a back layer restarts its
/// fill. At the default day of 3,600 s the light turns 0.0017 degrees a frame and the far front
/// is at most 15 frames old, so only a light switch or heavy time warp reaches it.
pub const MAX_LIGHT_TURN_RAD: f64 = 0.034_906_585_039_886_59;
/// A cascade's radius is chosen this much above its slice's sphere, the room its anchor has
/// before it moves.
pub const RADIUS_SLACK: f64 = 0.1;
/// Ratio between neighbouring radii of the ladder, `2^(1/8)`.
pub const RADIUS_STEP: f64 = 1.090_507_732_665_257_7;
/// A kept radius must hold the slice's sphere with at least this much room.
const MIN_SLACK: f64 = 0.04;
/// Steps of a 16 bit depth map.
const DEPTH_STEPS: f64 = 65_535.0;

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
    /// The far cascade's back layer, filled by slot residue over [`FAR_PARTS`] frames with one
    /// anchor and one basis for all parts and swapped with the front when complete; `None` for
    /// the other cascades.
    pub back: Option<LayerState>,
    /// The part of the back layer the next frame draws, 0 starting a new fill.
    pub next_part: u32,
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

/// Which chunk slots a cascade pass draws (D37).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotPart {
    /// Every visible caster.
    All,
    /// Casters in the slots `s` with `s % of == index`, part `index` of the far cascade's back
    /// layer.
    Slots {
        /// Parts of the layer, [`FAR_PARTS`].
        of: u32,
        /// This part, 0 to `of - 1`.
        index: u32,
    },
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
    pub part: SlotPart,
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

/// Shadow strength at `height_m` above the ground: 1 up to `shadow_fade_m[0]`, 0 from
/// `shadow_fade_m[1]`, smooth between.
pub fn shadow_fade(params: &LightingParams, height_m: f64) -> f64 {
    let [low, high] = params.shadow_fade_m;
    if height_m <= low {
        return 1.0;
    }
    if height_m >= high {
        return 0.0;
    }
    let t = (height_m - low) / (high - low).max(f64::MIN_POSITIVE);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// Far ends of the cascades in use for a camera `height_m` above the ground, and how many are
/// in use: `params.shadow_cascades` unless the cap makes a split no further than the one before.
pub fn cascade_splits(params: &LightingParams, height_m: f64) -> ([f64; MAX_CASCADES], usize) {
    let configured = (params.shadow_cascades as usize).min(MAX_CASCADES);
    let cap = params.shadow_distance_max_m;
    let h = height_m.max(0.0);
    let mut splits = [0.0; MAX_CASCADES];
    let mut count = 0;
    for i in 0..configured {
        let base = params.shadow_splits_m.get(i).copied().unwrap_or(cap);
        let factor = params.shadow_altitude_split_factors[i.min(2)];
        let far = base.max(factor * h).min(cap);
        if i > 0 && far <= splits[i - 1] * (1.0 + 1.0e-9) {
            break;
        }
        splits[i] = far;
        count = i + 1;
    }
    (splits, count)
}

/// Index of the cascade drawn in parts into a back layer: the last configured one, when there
/// are two or more.
pub fn far_cascade(params: &LightingParams) -> Option<usize> {
    let configured = (params.shadow_cascades as usize).min(MAX_CASCADES);
    (configured >= 2).then(|| configured - 1)
}

/// Centre distance along the view and radius of the smallest sphere holding the cone of half
/// angle `a` about the view, `tan^2 a = k2` (the frustum's half diagonal), cut at distance
/// `far` from its apex. From 45 degrees on, the circle where the cut meets the cone is a great
/// circle of the sphere and holds the apex and the cap inside; below, the apex and that circle
/// lie on the sphere.
fn sector_sphere(far: f64, k2: f64) -> (f64, f64) {
    let cos_a = 1.0 / (1.0 + k2).sqrt();
    if cos_a <= std::f64::consts::FRAC_1_SQRT_2 {
        (far * cos_a, far * (k2 / (1.0 + k2)).sqrt())
    } else {
        let r = far / (2.0 * cos_a);
        (r, r)
    }
}

/// The light basis for `w`, carrying `previous_u` over by projecting it off `w`, so the basis
/// turns with the light instead of flipping.
fn light_basis(w: DVec3, previous_u: Option<DVec3>) -> [DVec3; 3] {
    let u = previous_u
        .map(|u| u - w * u.dot(w))
        .filter(|u| u.length_squared() > 1.0e-6)
        .unwrap_or_else(|| w.any_orthonormal_vector())
        .normalize();
    [u, w.cross(u), w]
}

/// The smallest radius of the ladder at or above `radius_m`.
fn ladder_radius(radius_m: f64) -> f64 {
    let steps = (radius_m.max(1.0e-3).ln() / RADIUS_STEP.ln()).ceil();
    RADIUS_STEP.powf(steps)
}

/// Places `layer` for a slice sphere at `centre_m` of `slice_radius_m` in `basis`, rendered in
/// `frame`: keeps its radius while that holds the slice with room, and its anchor while the
/// slice stays inside, else moves the anchor by whole texels (and whole depth steps along the
/// light) towards the slice's centre.
fn place_layer(
    layer: &LayerState,
    centre_m: DVec3,
    slice_radius_m: f64,
    basis: [DVec3; 3],
    map_size: u32,
    frame: u64,
) -> LayerState {
    let placed = layer.rendered_frame.is_some() && layer.radius_m > 0.0;
    let wanted = slice_radius_m * (1.0 + RADIUS_SLACK);
    let keep_radius = placed
        && layer.radius_m >= slice_radius_m * (1.0 + MIN_SLACK)
        && layer.radius_m <= ladder_radius(wanted) * RADIUS_STEP;
    let radius_m = if keep_radius {
        layer.radius_m
    } else {
        ladder_radius(wanted)
    };
    let texel_m = 2.0 * radius_m / f64::from(map_size.max(1));
    let depth_step_m = 2.0 * radius_m / DEPTH_STEPS;
    let anchor_m = if !placed {
        centre_m
    } else if keep_radius && (centre_m - layer.anchor_m).length() + slice_radius_m <= radius_m {
        layer.anchor_m
    } else {
        let [u, v, w] = basis;
        let d = centre_m - layer.anchor_m;
        let snap = |axis: DVec3, step: f64| axis * ((d.dot(axis) / step).round() * step);
        layer.anchor_m + snap(u, texel_m) + snap(v, texel_m) + snap(w, depth_step_m)
    };
    LayerState {
        anchor_m,
        basis,
        radius_m,
        texel_m,
        rendered_frame: Some(frame),
    }
}

/// Fits the cascades for one frame: the splits from `params` and the height above the ground,
/// a bounding sphere per slice, anchors moved by whole texels, and which layers render this
/// frame (see the module documentation for the schedule). `states` holds one entry per cascade
/// and keeps them between frames; a layer's state changes only in the frame it renders, so it
/// always holds the placement the layer's content was rendered with.
pub fn fit_cascades(
    inputs: &CascadeInputs,
    params: &LightingParams,
    states: &mut [CascadeState],
) -> CascadePlan {
    let fade = shadow_fade(params, inputs.height_above_ground_m);
    let w = inputs.light_direction.normalize_or_zero();
    if fade <= 0.0 || w == DVec3::ZERO || states.is_empty() {
        return CascadePlan::NONE;
    }
    let (splits, count) = cascade_splits(params, inputs.height_above_ground_m);
    let count = count.min(states.len());
    // A cascade out of use holds a placement that ages; forgotten, it renders whole into its
    // front again the first frame it is back, instead of being read from an old anchor and
    // light basis while its back layer refills.
    for state in states.iter_mut().skip(count) {
        *state = CascadeState::default();
    }
    if count == 0 {
        return CascadePlan::NONE;
    }
    // A layer placed for another light (the sun before a switch to the moon with no frame
    // between, or a light turning fast under time warp) is forgotten before anything reads it.
    let min_cos = MAX_LIGHT_TURN_RAD.cos();
    let stale =
        |layer: &LayerState| layer.rendered_frame.is_some() && layer.basis[2].dot(w) < min_cos;
    for state in states.iter_mut().take(count) {
        if stale(&state.front) {
            *state = CascadeState::default();
        } else if state.back.as_ref().is_some_and(stale) {
            state.back = None;
            state.next_part = 0;
        }
    }
    let previous_u = states
        .iter()
        .take(count)
        .map(|s| s.front)
        .filter(|l| l.rendered_frame.is_some())
        .max_by_key(|l| l.rendered_frame)
        .map(|l| l.basis[0]);
    let basis = light_basis(w, previous_u);
    let forward = inputs.forward.normalize_or(DVec3::NEG_Z);
    let tan_y = inputs.tan_half_fov_y.abs();
    let tan_x = tan_y * inputs.aspect.abs();
    let k2 = tan_y * tan_y + tan_x * tan_x;
    let map_size = params.shadow_map_size;
    let far = far_cascade(params).filter(|&f| f < count);
    let mut plan = CascadePlan {
        count,
        fade,
        ..CascadePlan::NONE
    };
    for (i, state) in states.iter_mut().enumerate().take(count) {
        let split = splits[i];
        let (centre_m, slice_radius_m) = if Some(i) == far {
            (inputs.camera_m, split)
        } else {
            let (along, radius) = sector_sphere(split, k2);
            (inputs.camera_m + forward * along, radius)
        };
        let place = |layer: &LayerState| {
            place_layer(
                layer,
                centre_m,
                slice_radius_m,
                basis,
                map_size,
                inputs.frame,
            )
        };
        let render = if i == 0 || state.front.rendered_frame.is_none() {
            state.front = place(&state.front);
            state.next_part = 0;
            Some(PlannedRender {
                layer: CascadeLayer::Front,
                part: SlotPart::All,
            })
        } else if Some(i) == far {
            let part = state.next_part % FAR_PARTS;
            let back = match state.back {
                Some(back) if part > 0 => back,
                // A new fill starts from the front's placement, so the anchor keeps its texel
                // lattice from one fill to the next.
                _ => place(&state.front),
            };
            state.back = Some(back);
            state.next_part = (part + 1) % FAR_PARTS;
            if part + 1 == FAR_PARTS {
                state.front = LayerState {
                    rendered_frame: Some(inputs.frame),
                    ..back
                };
            }
            Some(PlannedRender {
                layer: CascadeLayer::Back,
                part: SlotPart::Slots {
                    of: FAR_PARTS,
                    index: part,
                },
            })
        } else if inputs.frame % 2 == ((i - 1) % 2) as u64 {
            state.front = place(&state.front);
            Some(PlannedRender {
                layer: CascadeLayer::Front,
                part: SlotPart::All,
            })
        } else {
            None
        };
        plan.cascades[i] = PlannedCascade {
            split_far_m: split,
            render,
        };
    }
    plan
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
mod tests;
