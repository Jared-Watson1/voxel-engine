//! The sun's shadow maps (D37) and the mountain shadows beyond them (D38, stretch): the frame's
//! shadow inputs ([`ShadowView`]), the uniform the lighting reads them through
//! ([`ShadowUniform`], group 3 binding 11 of the lighting pass), the shadow array with its
//! comparison sampler (bindings 0 and 1), the far shadow map (binding 2) and the passes that
//! fill them.
//!
//! Every matrix arrives camera relative (D4): `vx_core::shadow` fits the cascades in f64 and
//! [`ShadowView::from_fit`] turns the fit into [`ShadowCascade::lookup_view_proj`], the matrix
//! the cascade's front layer was rendered with, so a layer filling over several frames never
//! changes what the lighting reads. Light space: right handed, `w` towards the light, depth 0
//! on the light's side to 1 far in [`SHADOW_FORMAT`] compared with `LessEqual` (not reverse-Z).
//!
//! The cascade passes run before the main view's cull (D37): one compute pass culls the chunk
//! table once per layer rendered this frame, each through its own `CullView` slot (light box
//! planes with the near plane pushed `caster_reach_m` towards the light, no horizon test, the
//! slot part of the far cascade's back layer, and for the cascades rendered whole every frame or
//! every second frame the planes of [`receiver_planes`], which drop the casters whose shadow
//! cannot reach a receiver the cascade serves), and compacts each layer's casters into its own
//! region of the one compacted index buffer; the depth only draws follow with the terrain's
//! vertex stage (`shadow.wgsl`), timed as `"shadow 0"` to `"shadow 3"`, the first holding the
//! culls. Sharing one compute pass matters on the M1, where each boundary between dependent
//! passes costs about a quarter of a millisecond. The array holds one layer per cascade plus
//! the far cascade's back layer; which physical layer is the far cascade's front flips when its
//! back layer is complete, and the uniform tells the lookup.
//!
//! The pipeline culls front faces: what reaches the map is the depth where light leaves the
//! terrain, so a lit surface never compares against itself (no acne on lit ground, on chunk
//! borders or on transition faces, D22, D26) and only surfaces turned away from the light, dark
//! already, compare against their own depth. The terrain is a closed surface seen from the light
//! (heightfield, caves closed by their ceilings), so every shadow it casts has a back face
//! behind its front face.
//!
//! The far shadow pass (D38) is not built: its slot encodes nothing and the lighting binds a
//! 1 x 1 x 6 far shadow map.

use std::borrow::Cow;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat4, Vec3, Vec4};
use vx_core::shadow::{CascadeLayer, CascadePlan, CascadeState, MAX_CASCADES, SlotPart};

use crate::FrameInput;
use crate::cull::{CullView, ViewPlanes, light_planes, view_planes};
use crate::terrain::TerrainPass;
use crate::timing::GpuTimer;

/// Built in copy of `assets/shaders/shadow.wgsl`, the cascade depth pass.
pub(crate) const SHADOW_WGSL: &str = include_str!("../../../assets/shaders/shadow.wgsl");
/// The markers around the vertex section `shadow.wgsl` copies byte for byte from `terrain.wgsl`
/// (vertex decoding and Lengyel's secondary positions, D22, D23).
pub(crate) const VERTEX_SECTION_BEGIN: &str = "// BEGIN vertex decoding and secondary position";
pub(crate) const VERTEX_SECTION_END: &str = "// END vertex decoding and secondary position";

/// The vertex section of `source`, from its BEGIN marker up to its END marker, `None` without
/// both in that order.
pub(crate) fn vertex_section(source: &str) -> Option<&str> {
    let begin = source.find(VERTEX_SECTION_BEGIN)?;
    let end = begin + source[begin..].find(VERTEX_SECTION_END)?;
    Some(&source[begin..end])
}

/// The cascade pipelines and the source they were built from, ready to replace the current ones
/// after a hot reload of `terrain.wgsl` ([`ShadowPass::prepare_terrain_reload`]).
pub(crate) struct TerrainReload {
    source: String,
    pipelines: Option<Pipelines>,
}
/// Built in copy of `assets/shaders/shadow_sample.wgsl`, part of the lighting module.
pub(crate) const SHADOW_SAMPLE_WGSL: &str =
    include_str!("../../../assets/shaders/shadow_sample.wgsl");

/// Format of the shadow array (D37): 16 bit depth, 0.8 mm per step over cascade 0's sphere.
pub const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth16Unorm;
/// Format of the far shadow map (D38): the height above which the light is visible per node.
pub(crate) const FAR_SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
/// Constant depth bias of every cascade in depth steps. Front face culling leaves only faces
/// turned from the light comparing against themselves, so one step for the 16 bit rounding and
/// one for the PCF taps' spread is enough.
const DEPTH_BIAS_STEPS: f32 = 2.0;
/// Normal offset in texels, scaled by `1 - n.l` in the lookup (Holbert 2011, "Normal Offset
/// Shadows", GDC poster, as summarised by MJP, https://therealmjp.github.io/posts/shadow-maps/).
const NORMAL_OFFSET_TEXELS: f32 = 1.5;
/// Cascade renders a frame can hold: every cascade at once on the first frame, which renders
/// each layer whole.
const RENDER_SLOTS: usize = MAX_CASCADES;
/// Byte distance between two [`PassView`]s, the largest `min_uniform_buffer_offset_alignment` a
/// device may require.
const PASS_VIEW_STRIDE: u64 = 256;
/// Timer names of the cascade passes, culls included ([`crate::GpuTimings::SHADOW_PASSES`]).
const PASS_NAMES: [&str; MAX_CASCADES] = ["shadow 0", "shadow 1", "shadow 2", "shadow 3"];
/// Without unclipped depth the light's near plane moves this many sphere diameters in front of
/// the sphere, so a long caster triangle crossing it and pancaked to depth 0 drags its depth
/// only through the margin, where no receiver lies (D37). A chunk drawn at a cascade's distance
/// is at most about the cascade's size, so one diameter covers its triangles.
const PANCAKE_MARGIN: f32 = 1.0;
/// Environment variable that turns on the M4 measurement gate (D37): instead of the cascades, a
/// depth only redraw of the main view's compacted list into one layer, timed as `"shadow 0"`,
/// with the main view's cull and compaction timed before it as `"shadow 1"`. `front` draws with
/// the cascades' front face culling, `vertex` collapses every triangle after the vertex stage;
/// any other value but `0` culls back faces as the G-buffer pass does.
const GATE_ENV: &str = "VX_SHADOW_GATE";

/// The variant of the measurement gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Gate {
    /// Back face culling, the G-buffer pass's triangles.
    Back,
    /// Front face culling, the cascades' triangles.
    Front,
    /// Every vertex shaded, every triangle collapsed before rasterisation.
    VertexOnly,
}

impl Gate {
    fn from_env() -> Option<Self> {
        let value = std::env::var(GATE_ENV).ok()?;
        match value.as_str() {
            "0" | "" => None,
            "front" => Some(Self::Front),
            "vertex" => Some(Self::VertexOnly),
            _ => Some(Self::Back),
        }
    }
}

/// Which chunk slots a cascade pass draws (D37).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderPart {
    /// Every visible caster.
    All,
    /// The casters in the chunk slots `s` with `s % of == index`: part `index` of the far
    /// cascade's back layer, which part 0 clears and the last part completes.
    Slots {
        /// Parts of the layer (`vx_core::shadow::FAR_PARTS`).
        of: u32,
        /// This part, 0 to `of - 1`.
        index: u32,
    },
}

impl RenderPart {
    /// The pass keeps the layer's content: a part after the first.
    fn loads(self) -> bool {
        matches!(self, Self::Slots { index, .. } if index > 0)
    }

    /// The pass completes the layer.
    fn completes(self) -> bool {
        match self {
            Self::All => true,
            Self::Slots { of, index } => index + 1 >= of,
        }
    }
}

/// The layer of a cascade a pass renders into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowLayer {
    /// The layer the lighting reads.
    Front,
    /// The far cascade's back layer, swapped with the front when its last part is in.
    Back,
}

/// A cascade render in this frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CascadeRender {
    /// Camera relative metres to the layer's light clip space.
    pub view_proj: Mat4,
    /// The chunk slots drawn.
    pub part: RenderPart,
    /// The layer written.
    pub layer: ShadowLayer,
}

/// One cascade as the lighting reads it, and its render this frame if any.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowCascade {
    /// The matrix the front layer was rendered with: camera relative metres to its light clip
    /// space.
    pub lookup_view_proj: Mat4,
    /// Width of one texel in metres; 0 while the front layer holds nothing yet, which the
    /// lookup treats as lit.
    pub texel_m: f32,
    /// Far end of the cascade's split, metres from the camera.
    pub split_far_m: f32,
    /// The render this frame, `None` when the cascade keeps its maps.
    pub render: Option<CascadeRender>,
}

impl Default for ShadowCascade {
    fn default() -> Self {
        Self {
            lookup_view_proj: Mat4::IDENTITY,
            texel_m: 0.0,
            split_far_m: 0.0,
            render: None,
        }
    }
}

/// The light the cascades follow: the sun, or the moon at night (D43).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowLight {
    /// Unit direction towards the light in body fixed axes.
    pub direction: Vec3,
    /// Illuminance of the light above the atmosphere in the renderer's units, per channel.
    pub illuminance: Vec3,
}

/// The shadows of one frame (D37).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowView {
    /// The light the cascades were fitted to.
    pub light: ShadowLight,
    /// Per cascade; the entries from `count` on are unused.
    pub cascades: [ShadowCascade; 4],
    /// Cascades in use, 0 to 4.
    pub count: u32,
    /// Shadow strength from 1 near the ground to 0 above `LightingParams::shadow_fade_m`.
    pub fade: f32,
}

impl ShadowView {
    /// The view of a frame's fit (`vx_core::shadow::fit_cascades` with `plan` and the `states`
    /// it updated) for a camera at `camera_m` (body fixed, relative to the planet centre): every
    /// matrix camera relative, formed in f64 by `vx_core::shadow::cascade_view_proj` (D4).
    /// `None` when the plan has no cascades.
    pub fn from_fit(
        light: ShadowLight,
        plan: &CascadePlan,
        states: &[CascadeState],
        camera_m: DVec3,
    ) -> Option<Self> {
        let count = plan.count.min(states.len()).min(MAX_CASCADES);
        if count == 0 || plan.fade <= 0.0 {
            return None;
        }
        let mut cascades = [ShadowCascade::default(); 4];
        for (i, cascade) in cascades.iter_mut().enumerate().take(count) {
            let state = &states[i];
            let planned = &plan.cascades[i];
            let render = planned.render.map(|r| {
                let layer = match r.layer {
                    CascadeLayer::Front => state.front,
                    CascadeLayer::Back => state.back.unwrap_or(state.front),
                };
                CascadeRender {
                    view_proj: vx_core::shadow::cascade_view_proj(&layer, camera_m),
                    part: match r.part {
                        SlotPart::All => RenderPart::All,
                        SlotPart::Slots { of, index } => RenderPart::Slots { of, index },
                    },
                    layer: match r.layer {
                        CascadeLayer::Front => ShadowLayer::Front,
                        CascadeLayer::Back => ShadowLayer::Back,
                    },
                }
            });
            *cascade = ShadowCascade {
                lookup_view_proj: vx_core::shadow::cascade_view_proj(&state.front, camera_m),
                texel_m: if state.front.rendered_frame.is_some() {
                    state.front.texel_m as f32
                } else {
                    0.0
                },
                split_far_m: planned.split_far_m as f32,
                render,
            };
        }
        Some(Self {
            light,
            cascades,
            count: count as u32,
            fade: plan.fade as f32,
        })
    }
}

/// The shadow array's shape (D37), from `LightingParams`: set once and whenever the lighting
/// configuration changes ([`crate::Renderer::set_shadow_maps`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowMaps {
    /// Edge of every layer in texels, `LightingParams::shadow_map_size`.
    pub size: u32,
    /// Cascades, `LightingParams::shadow_cascades`; the far cascade gets a back layer when
    /// there are two or more.
    pub cascades: u32,
    /// How far towards the light a cascade's cull reaches for casters,
    /// `LightingParams::shadow_caster_reach_m`.
    pub caster_reach_m: f32,
}

impl ShadowMaps {
    /// Layers of the array: one per cascade plus the far cascade's back layer.
    pub fn layers(&self) -> u32 {
        let cascades = self.cascades.min(MAX_CASCADES as u32);
        cascades + u32::from(cascades >= 2)
    }

    /// GPU bytes of the array, counted under `Budgets::GPU_FRAME_RESOURCES_BYTES` (D46): 33.6 MB
    /// at the defaults (four 2048 square layers of two bytes).
    pub fn bytes(&self) -> usize {
        let size = self.size as usize;
        size * size * self.layers() as usize * crate::texel_bytes(SHADOW_FORMAT)
    }
}

/// The planet's elevation for the far shadow pass (D38): six faces of `(cells_per_face + 1)^2`
/// nodes, face major, row major, in metres relative to the mean radius, sampled through the cube
/// sphere mapping of D21 like the [`crate::WaterLevelMap`], so the renderer never depends on the
/// generator. Shared, not copied, by the renderer.
#[derive(Debug, Clone)]
pub struct ElevationMap {
    /// Cells per face edge; every face holds `cells_per_face + 1` nodes per edge.
    pub cells_per_face: u32,
    /// Elevation per node.
    pub heights_m: Arc<[f32]>,
}

impl ElevationMap {
    /// The map of `heights_m`, laid out as `PlanetAtlas::elevation_layers` in `vx_worldgen`.
    pub fn new(cells_per_face: u32, heights_m: &[f32]) -> Self {
        Self {
            cells_per_face,
            heights_m: Arc::from(heights_m),
        }
    }
}

/// Matches `struct Shadow` in `assets/shaders/shadow_sample.wgsl` (engineering rule 9).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct ShadowUniform {
    /// Per cascade: camera relative metres to the cascade's light clip space.
    pub view_proj: [[[f32; 4]; 4]; 4],
    /// Per cascade, x: texel size in metres (0 for a layer that holds nothing yet). y: far end
    /// of the split. z: depth bias in depth units. w: normal offset in texels.
    pub cascades: [[f32; 4]; 4],
    /// xyz: unit direction towards the shadow light. w: 0.
    pub light_direction: [f32; 4],
    /// rgb: illuminance of the shadow light. w: 0.
    pub light_illuminance: [f32; 4],
    /// Cascades in use, 0 without shadows.
    pub count: u32,
    /// Shadow strength from 1 to 0.
    pub fade: f32,
    /// Array layer of each cascade's front, four bits per cascade from bit 0.
    pub layers: u32,
    /// Pads the struct to 368 bytes. Always 0.
    pub padding: u32,
}

const _: () = assert!(size_of::<ShadowUniform>() == 368);
const _: () = assert!(std::mem::offset_of!(ShadowUniform, cascades) == 256);
const _: () = assert!(std::mem::offset_of!(ShadowUniform, light_direction) == 320);
const _: () = assert!(std::mem::offset_of!(ShadowUniform, count) == 352);

impl ShadowUniform {
    /// The uniform of `view` with the cascades' front layers at `layers` (four bits each) and
    /// every matrix premultiplied by `remap`; no cascades without a view.
    pub(crate) fn new(view: Option<&ShadowView>, layers: u32, remap: Mat4) -> Self {
        let bias = DEPTH_BIAS_STEPS / f32::from(u16::MAX);
        match view {
            Some(v) => Self {
                view_proj: v
                    .cascades
                    .map(|c| (remap * c.lookup_view_proj).to_cols_array_2d()),
                cascades: v
                    .cascades
                    .map(|c| [c.texel_m, c.split_far_m, bias, NORMAL_OFFSET_TEXELS]),
                light_direction: v.light.direction.extend(0.0).to_array(),
                light_illuminance: v.light.illuminance.extend(0.0).to_array(),
                count: v.count.min(4),
                fade: v.fade,
                layers,
                padding: 0,
            },
            None => Self {
                view_proj: [Mat4::IDENTITY.to_cols_array_2d(); 4],
                cascades: [[0.0, 0.0, bias, NORMAL_OFFSET_TEXELS]; 4],
                light_direction: [0.0, 1.0, 0.0, 0.0],
                light_illuminance: [0.0; 4],
                count: 0,
                fade: 0.0,
                layers: 0,
                padding: 0,
            },
        }
    }
}

/// Widening of the receiver pyramid's half angles in radians: a middle cascade rendered on one
/// frame is read on the next, when the camera may have turned (D37).
const RECEIVER_TURN_MARGIN_RAD: f32 = 0.1;
/// Frames a middle cascade's layer is read after the frame that renders it: cascades 1 and 2
/// render on alternate frames (`vx_core::shadow::fit_cascades`), so a layer serves its own
/// frame and the next one.
const MIDDLE_CASCADE_REUSE_FRAMES: f32 = 1.0;
/// Fastest camera the receiver pyramid's travel margin covers: 3,000 km/h, the top of a low
/// flight where the near and middle cascades still hold terrain.
const RECEIVER_MAX_SPEED_M_S: f32 = 3_000.0 / 3.6;
/// Longest frame the travel margin covers (30 frames per second); a slower frame at full speed
/// may drop casters of the farthest receivers of a middle cascade for one frame.
const RECEIVER_MAX_FRAME_S: f32 = 1.0 / 30.0;
/// Metres the receiver pyramid grows by at both ends, its apex behind the camera and its far
/// cap beyond the split: the camera's travel between a middle cascade's render and its last
/// read, 27.8 m at [`RECEIVER_MAX_SPEED_M_S`] over one [`RECEIVER_MAX_FRAME_S`] frame (13.9 m
/// per frame at 60 frames per second).
const RECEIVER_TRAVEL_MARGIN_M: f32 =
    RECEIVER_MAX_SPEED_M_S * RECEIVER_MAX_FRAME_S * MIDDLE_CASCADE_REUSE_FRAMES;
/// Texels the receivers' outline grows by in the map: the lookup's tent filter reaches 1.5
/// texels and its normal offset a few more (`shadow_sample.wgsl`).
const RECEIVER_FILTER_MARGIN_TEXELS: f32 = 8.0;

/// Planes that keep a cascade's casters to those whose shadow can fall on a receiver it serves
/// (M4.7). The lookup picks a cascade for points of the view frustum closer than its split
/// (`shadow_sample.wgsl`), so its receivers lie in the pyramid of the view frustum cut at the
/// split. A caster shadows the points behind it along the light, so the casters that matter lie
/// in that pyramid swept towards the light: in the light's clip space the prism over the
/// pyramid's outline, no deeper than the pyramid's deepest point. The outline's edges and that
/// depth give up to six planes, camera relative like the light box's; the pyramid is widened by
/// [`RECEIVER_TURN_MARGIN_RAD`] and [`RECEIVER_TRAVEL_MARGIN_M`] and its outline by
/// [`RECEIVER_FILTER_MARGIN_TEXELS`]. `view_proj` is the camera's (reverse-Z perspective,
/// rotation only view), `light_view_proj` the cascade's orthographic one, `size` the layer's
/// texels across. No planes when the view is not a perspective one.
pub(crate) fn receiver_planes(
    view_proj: Mat4,
    light_view_proj: Mat4,
    split_far_m: f32,
    size: u32,
) -> Vec<[f32; 4]> {
    let (r0, r1, r3) = (view_proj.row(0), view_proj.row(1), view_proj.row(3));
    let forward = r3.truncate();
    let (fx, fy) = (r0.truncate().length(), r1.truncate().length());
    if forward.length_squared() < 0.5 || fx <= 0.0 || fy <= 0.0 || split_far_m <= 0.0 {
        return Vec::new();
    }
    let forward = forward.normalize();
    let right = r0.truncate() / fx;
    let up = r1.truncate() / fy;
    let widen = |f: f32| ((1.0 / f).atan() + RECEIVER_TURN_MARGIN_RAD).tan();
    let (tx, ty) = (widen(fx), widen(fy));
    // The apex moves back by the travel and the far cap forward by it, so the receivers of the
    // frame that reads the layer next lie inside whichever way the camera moved.
    let apex = -forward * RECEIVER_TRAVEL_MARGIN_M;
    let depth = split_far_m + 2.0 * RECEIVER_TRAVEL_MARGIN_M;
    let mut points = vec![apex];
    for (sx, sy) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        points.push(apex + depth * (forward + sx * tx * right + sy * ty * up));
    }
    let (l0, l1, l2) = (
        light_view_proj.row(0),
        light_view_proj.row(1),
        light_view_proj.row(2),
    );
    let clip: Vec<glam::Vec2> = points
        .iter()
        .map(|p| glam::Vec2::new(l0.dot(p.extend(1.0)), l1.dot(p.extend(1.0))))
        .collect();
    let hull = convex_hull(&clip);
    if hull.len() < 3 {
        return Vec::new();
    }
    let mut planes = Vec::with_capacity(hull.len() + 1);
    let margin = RECEIVER_FILTER_MARGIN_TEXELS * 2.0 / size.max(1) as f32;
    for (k, &a) in hull.iter().enumerate() {
        let b = hull[(k + 1) % hull.len()];
        let edge = b - a;
        // Counter clockwise outline: the inside lies to the left of each edge.
        let n = glam::Vec2::new(-edge.y, edge.x);
        let length = n.length();
        if length <= 0.0 {
            continue;
        }
        let plane = l0 * n.x + l1 * n.y - Vec4::W * (n.dot(a) - margin * length);
        let scale = plane.truncate().length();
        if scale > 0.0 {
            planes.push((plane / scale).to_array());
        }
    }
    let deepest = points
        .iter()
        .map(|p| l2.dot(p.extend(1.0)))
        .fold(f32::MIN, f32::max);
    let plane = Vec4::W * deepest - l2;
    let scale = plane.truncate().length();
    if scale > 0.0 {
        planes.push((plane / scale).to_array());
    }
    planes
}

/// Counter clockwise convex hull of `points` (Andrew's monotone chain), without collinear
/// points.
fn convex_hull(points: &[glam::Vec2]) -> Vec<glam::Vec2> {
    let mut sorted = points.to_vec();
    sorted.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    if sorted.len() < 3 {
        return sorted;
    }
    let cross = |o: glam::Vec2, a: glam::Vec2, b: glam::Vec2| (a - o).perp_dot(b - o);
    let mut hull: Vec<glam::Vec2> = Vec::with_capacity(2 * sorted.len());
    let chain = |hull: &mut Vec<glam::Vec2>, p: glam::Vec2, start: usize| {
        while hull.len() >= start + 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
        {
            hull.pop();
        }
        hull.push(p);
    };
    for &p in &sorted {
        chain(&mut hull, p, 0);
    }
    hull.pop();
    let start = hull.len();
    for &p in sorted.iter().rev() {
        chain(&mut hull, p, start);
    }
    hull.pop();
    hull
}

/// Matches `struct PassView` in `assets/shaders/shadow.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct PassView {
    view_proj: [[f32; 4]; 4],
}

/// The depth remap of the pancaking path: the depth range `[-m, 1]` of a light box to `[0, 1]`
/// with `m` [`PANCAKE_MARGIN`], so the near plane lies a margin in front of the sphere.
fn pancake_remap() -> Mat4 {
    let m = PANCAKE_MARGIN;
    Mat4::from_cols(
        Vec4::X,
        Vec4::Y,
        Vec4::new(0.0, 0.0, 1.0 / (1.0 + m), 0.0),
        Vec4::new(0.0, 0.0, m / (1.0 + m), 1.0),
    )
}

/// Turns the main view's reverse-Z clip depth `z` into `w - z`, near 0 and far 1, so the
/// measurement gate draws the main view with the cascade pipeline's `LessEqual`.
fn reverse_z_flip() -> Mat4 {
    Mat4::from_cols(
        Vec4::X,
        Vec4::Y,
        Vec4::new(0.0, 0.0, -1.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 1.0),
    )
}

/// One cascade pass of this frame.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PlannedPass {
    cascade: usize,
    /// Physical array layer written.
    layer: u32,
    /// Keep the layer's content: a part of a back layer after the first.
    load: bool,
    /// The cull planes of the pass's casters, light space with the caster reach (D37).
    planes: ViewPlanes,
}

/// The shadow array with its views; a 1 x 1 stub until [`ShadowPass::configure`] and for a shape
/// with no layers (no cascades), which [`ShadowMaps::bytes`] counts as nothing.
struct Maps {
    shape: Option<ShadowMaps>,
    array: wgpu::TextureView,
    layers: Vec<wgpu::TextureView>,
    /// Set after creation: every layer is cleared to 1 (lit) before the first cascade pass.
    clear: bool,
}

impl Maps {
    fn new(device: &wgpu::Device, shape: Option<ShadowMaps>) -> Self {
        let layered = shape.filter(|s| s.layers() > 0);
        let (size, layer_count) = layered.map_or((1, 1), |s| (s.size.max(1), s.layers()));
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(if layered.is_some() {
                "shadow array"
            } else {
                "shadow array (stub)"
            }),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: layer_count,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let array = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let layers = (0..layer_count)
            .map(|layer| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("shadow layer"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        Self {
            shape,
            array,
            layers,
            clear: true,
        }
    }
}

/// The shadow array, the far shadow map and the uniform the lighting binds, and the cascade and
/// far shadow passes.
pub(crate) struct ShadowPass {
    uniform: wgpu::Buffer,
    maps: Maps,
    sampler: wgpu::Sampler,
    far: wgpu::TextureView,
    pass_views: wgpu::Buffer,
    pass_layout: wgpu::BindGroupLayout,
    pass_bind_group: wgpu::BindGroup,
    /// Built on the first frame from the terrain's frame layout, which outlives every chunk
    /// table growth.
    pipelines: Option<Pipelines>,
    /// The `shadow.wgsl` the pipelines are built from, kept so a reload before the first frame
    /// still applies.
    source: String,
    /// The device leaves depth unclipped (`Features::DEPTH_CLIP_CONTROL`); otherwise pancaking.
    unclipped: bool,
    /// Physical layer of the far cascade's front.
    far_front: u32,
    passes: Vec<PlannedPass>,
    gate: Option<Gate>,
    /// Changes whenever a view above is replaced, so the lighting rebuilds its bind group.
    generation: u64,
}

impl ShadowPass {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self::with_depth_clip(
            device,
            device
                .features()
                .contains(wgpu::Features::DEPTH_CLIP_CONTROL),
        )
    }

    /// As [`ShadowPass::new`]; `unclipped` false forces the pancaking path (tests).
    pub(crate) fn with_depth_clip(device: &wgpu::Device, unclipped: bool) -> Self {
        crate::check_shader(device, "shadow.wgsl", SHADOW_WGSL)
            .expect("the built in shadow shader must compile");
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow uniform"),
            size: size_of::<ShadowUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow comparison"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let far = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("far shadow map (stub)"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 6,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FAR_SHADOW_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
        let pass_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow pass view"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(size_of::<PassView>() as u64),
                },
                count: None,
            }],
        });
        let pass_views = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow pass views"),
            size: RENDER_SLOTS as u64 * PASS_VIEW_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pass_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow pass view"),
            layout: &pass_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &pass_views,
                    offset: 0,
                    size: wgpu::BufferSize::new(size_of::<PassView>() as u64),
                }),
            }],
        });
        let gate = Gate::from_env();
        if let Some(gate) = gate {
            tracing::warn!(
                "{GATE_ENV} set: the shadow passes redraw the main view depth only (the M4 gate, \
                 {gate:?})"
            );
        }
        Self {
            uniform,
            maps: Maps::new(device, None),
            sampler,
            far,
            pass_views,
            pass_layout,
            pass_bind_group,
            pipelines: None,
            source: SHADOW_WGSL.to_string(),
            unclipped,
            far_front: 0,
            passes: Vec::new(),
            gate,
            generation: 0,
        }
    }

    /// Sizes the array; the same shape again keeps it and its content.
    pub(crate) fn configure(&mut self, device: &wgpu::Device, shape: ShadowMaps) {
        let shape = ShadowMaps {
            size: shape.size.max(1),
            cascades: shape.cascades.min(MAX_CASCADES as u32),
            caster_reach_m: shape.caster_reach_m.max(0.0),
        };
        if self.maps.shape == Some(shape) {
            return;
        }
        let resized = self
            .maps
            .shape
            .is_none_or(|old| old.size != shape.size || old.layers() != shape.layers());
        if resized {
            self.maps = Maps::new(device, Some(shape));
            self.generation += 1;
            self.far_front = shape.cascades.saturating_sub(1);
        } else {
            self.maps.shape = Some(shape);
        }
    }

    /// GPU bytes of the shadow array, 0 for the stub (D46).
    pub(crate) fn bytes(&self) -> usize {
        self.maps.shape.map_or(0, |s| s.bytes())
    }

    /// The far cascade's index and its back layer, when the array has one.
    fn far_cascade(&self) -> Option<(usize, u32)> {
        let shape = self.maps.shape?;
        (shape.cascades >= 2).then(|| {
            let far = shape.cascades - 1;
            let back = if self.far_front == far { far + 1 } else { far };
            (far as usize, back)
        })
    }

    fn front_layer(&self, cascade: usize) -> u32 {
        match self.far_cascade() {
            Some((far, _)) if far == cascade => self.far_front,
            _ => cascade as u32,
        }
    }

    /// Plans the frame's cascade passes, writes their cull views and pass views, then the
    /// frame's [`ShadowUniform`] with the front layers after this frame's swap.
    pub(crate) fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &FrameInput,
        terrain: &TerrainPass,
    ) {
        self.passes.clear();
        if self.pipelines.is_none() {
            match Pipelines::new(
                device,
                terrain.frame_layout(),
                &self.pass_layout,
                &self.source,
                self.unclipped,
                self.gate,
            ) {
                Ok(pipelines) => self.pipelines = Some(pipelines),
                Err(e) => tracing::error!("shadow pipelines: {e}"),
            }
        }
        let remap = if self.unclipped {
            Mat4::IDENTITY
        } else {
            pancake_remap()
        };
        if self.gate.is_some() {
            let view = PassView {
                view_proj: (reverse_z_flip() * frame.view_proj).to_cols_array_2d(),
            };
            queue.write_buffer(&self.pass_views, 0, bytemuck::bytes_of(&view));
            queue.write_buffer(
                &self.uniform,
                0,
                bytemuck::bytes_of(&ShadowUniform::new(None, 0, remap)),
            );
            return;
        }
        let shape = self.maps.shape;
        let view = frame
            .shadow
            .as_ref()
            .filter(|v| v.count > 0 && v.fade > 0.0 && shape.is_some_and(|s| s.cascades > 0));
        if let (Some(view), Some(shape)) = (view, shape) {
            let count = (view.count as usize).min(shape.cascades as usize);
            for (cascade, c) in view.cascades.iter().enumerate().take(count) {
                let Some(render) = c.render else {
                    continue;
                };
                let (layer, swap) = match render.layer {
                    ShadowLayer::Front => (self.front_layer(cascade), None),
                    ShadowLayer::Back => match self.far_cascade() {
                        Some((far, back)) if far == cascade => {
                            (back, render.part.completes().then_some(back))
                        }
                        _ => continue,
                    },
                };
                let k = self.passes.len();
                if k >= RENDER_SLOTS {
                    break;
                }
                let view_proj = remap * render.view_proj;
                let reach_depth = shape.caster_reach_m * view_proj.row(2).truncate().length();
                let (of, index) = match render.part {
                    RenderPart::All => (0, 0),
                    RenderPart::Slots { of, index } => (of, index),
                };
                let mut planes = light_planes(view_proj, reach_depth).to_vec();
                // Cascade 0 renders every frame and the middle cascades every second one, so their
                // casters can be bound to the receivers of this frame's view (with a margin for
                // the next). The far cascade's layer serves for many frames while the camera
                // turns, so it keeps every caster in its box.
                let far = self.far_cascade().is_some_and(|(f, _)| f == cascade);
                if cascade == 0 || !far {
                    planes.extend(receiver_planes(
                        frame.view_proj,
                        view_proj,
                        c.split_far_m,
                        shape.size,
                    ));
                }
                let planes = view_planes(&planes);
                terrain.cull().write_view(
                    queue,
                    1 + k as u32,
                    &CullView::new(&planes, false).with_slots(of, index),
                );
                queue.write_buffer(
                    &self.pass_views,
                    k as u64 * PASS_VIEW_STRIDE,
                    bytemuck::bytes_of(&PassView {
                        view_proj: view_proj.to_cols_array_2d(),
                    }),
                );
                self.passes.push(PlannedPass {
                    cascade,
                    layer,
                    load: render.part.loads(),
                    planes,
                });
                if let Some(front) = swap {
                    self.far_front = front;
                }
            }
        }
        let layers = (0..MAX_CASCADES)
            .map(|i| (self.front_layer(i) & 0xf) << (4 * i))
            .fold(0, |a, b| a | b);
        let uniform = ShadowUniform::new(view, layers, remap);
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
    }

    /// The cascade renders of this frame the vegetation casts into (D59): those of the first
    /// `cascades` cascades that start their layer (a far cascade's later parts keep it), with
    /// their pass index and light planes.
    pub(crate) fn vegetation_draws(&self, cascades: u32) -> Vec<crate::vegetation::ShadowDraw> {
        if self.gate.is_some() {
            return Vec::new();
        }
        self.passes
            .iter()
            .enumerate()
            .filter(|(_, p)| p.cascade < cascades as usize && !p.load)
            .map(|(k, p)| crate::vegetation::ShadowDraw {
                pass: k,
                planes: p.planes,
                cascade: p.cascade,
            })
            .collect()
    }

    /// Layout of the light view of a cascade pass, bound at a dynamic offset (group 2 of the
    /// vegetation's shadow pipeline).
    pub(crate) fn pass_layout(&self) -> &wgpu::BindGroupLayout {
        &self.pass_layout
    }

    /// Whether casters keep unclipped depth (`Features::DEPTH_CLIP_CONTROL`) or pancake.
    pub(crate) fn unclipped(&self) -> bool {
        self.unclipped
    }

    /// The cascade passes, serially before the main view's cull (D37): per planned layer a cull
    /// of the terrain into the compacted buffer through its own `CullView` and a depth only
    /// draw, timed together as `"shadow 0"` to `"shadow 3"`; the vegetation draws after the
    /// terrain in the passes it casts into (D59). The main view's cull resets the counters it
    /// reads, so it sees none of these.
    pub(crate) fn encode_cascades(
        &mut self,
        _device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        terrain: &TerrainPass,
        vegetation: &crate::vegetation::VegetationPass,
        timer: &mut GpuTimer,
    ) {
        profiling::scope!("shadow cascades");
        if std::mem::take(&mut self.maps.clear) && self.maps.shape.is_some() {
            for layer in &self.maps.layers {
                encoder.begin_render_pass(&depth_pass(layer, false, None));
            }
        }
        let Some(pipelines) = &self.pipelines else {
            return;
        };
        if self.gate.is_some() {
            self.encode_gate(encoder, terrain, timer, &pipelines.gate);
            return;
        }
        if self.passes.is_empty() {
            return;
        }
        // One compute pass culls and compacts every layer of the frame into its own region,
        // then the depth passes follow; the first pass's span holds the culls.
        let views: Vec<u32> = (0..self.passes.len()).map(|k| 1 + k as u32).collect();
        let start = timer.marker(encoder);
        terrain
            .cull()
            .encode_views(encoder, terrain.slot_count(), &views);
        for (k, planned) in self.passes.iter().enumerate() {
            let writes = if k == 0 {
                timer.render_writes_since(PASS_NAMES[planned.cascade], start)
            } else {
                timer.render_writes(PASS_NAMES[planned.cascade])
            };
            let mut pass = encoder.begin_render_pass(&depth_pass(
                &self.maps.layers[planned.layer as usize],
                planned.load,
                writes,
            ));
            self.draw(&mut pass, &pipelines.cascade, terrain, k, views[k]);
            vegetation.draw_shadow(
                &mut pass,
                k,
                &self.pass_bind_group,
                (k as u64 * PASS_VIEW_STRIDE) as u32,
            );
        }
    }

    /// The M4 measurement gate: the main view's cull and compaction (`"shadow 1"`), then its
    /// compacted list redrawn depth only into one layer (`"shadow 0"`) with the G-buffer pass's
    /// culling.
    fn encode_gate(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        terrain: &TerrainPass,
        timer: &mut GpuTimer,
        pipeline: &wgpu::RenderPipeline,
    ) {
        let Some(layer) = self
            .maps
            .layers
            .first()
            .filter(|_| self.maps.shape.is_some())
        else {
            return;
        };
        let start = timer.marker(encoder);
        terrain
            .cull()
            .encode(encoder, terrain.slot_count(), crate::cull::MAIN_VIEW);
        timer.span_to_next("shadow 1", start);
        let mut pass =
            encoder.begin_render_pass(&depth_pass(layer, false, timer.render_writes("shadow 0")));
        self.draw(&mut pass, pipeline, terrain, 0, crate::cull::MAIN_VIEW);
        self.draw(&mut pass, pipeline, terrain, 0, crate::cull::FADE_VIEW);
    }

    /// Draws the compacted list of cull view `view` with pass view `slot`.
    fn draw(
        &self,
        pass: &mut wgpu::RenderPass,
        pipeline: &wgpu::RenderPipeline,
        terrain: &TerrainPass,
        slot: usize,
        view: u32,
    ) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, terrain.frame_bind_group(), &[]);
        pass.set_bind_group(
            1,
            &self.pass_bind_group,
            &[(slot as u64 * PASS_VIEW_STRIDE) as u32],
        );
        pass.set_index_buffer(
            terrain.cull().compacted().slice(..),
            wgpu::IndexFormat::Uint32,
        );
        pass.draw_indexed_indirect(
            terrain.cull().counters(),
            crate::cull::CullPass::draw_args_offset(view),
        );
    }

    /// The far shadow pass over the elevation map, timed as `"far shadow"` (D38, stretch, not
    /// built: encodes nothing).
    pub(crate) fn encode_far(
        &mut self,
        _device: &wgpu::Device,
        _encoder: &mut wgpu::CommandEncoder,
        _timer: &mut GpuTimer,
    ) {
    }

    /// Uploads the planet's elevation for the far shadow pass (D38, stretch, not built: stores
    /// nothing).
    pub(crate) fn set_elevation_map(
        &mut self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _map: &ElevationMap,
    ) {
    }

    /// Rebuilds the cascade pipelines from new `shadow.wgsl` source; on any error the previous
    /// pipelines and source stay (engineering rule 9). Before the first frame the source is only
    /// compiled and kept for the first build.
    pub(crate) fn reload(&mut self, device: &wgpu::Device, source: &str) -> Result<(), String> {
        let pipelines = self.build(device, source)?;
        self.commit(source.to_string(), pipelines);
        Ok(())
    }

    /// Builds the cascade pipelines of a hot reload of `terrain.wgsl` without replacing any:
    /// the depth pass places casters with a copy of the terrain's vertex section (D22, D23), so
    /// the current `shadow.wgsl` source with that section taken from `terrain_source` must build
    /// before the terrain's own pipeline is replaced (rule 9). A source without the section's
    /// markers, or a section the depth pass cannot compile, is refused.
    pub(crate) fn prepare_terrain_reload(
        &self,
        device: &wgpu::Device,
        terrain_source: &str,
    ) -> Result<TerrainReload, String> {
        let section = vertex_section(terrain_source).ok_or_else(|| {
            "terrain.wgsl lacks the vertex section markers shadow.wgsl copies".to_string()
        })?;
        let own = vertex_section(&self.source)
            .ok_or_else(|| "shadow.wgsl lacks its vertex section markers".to_string())?;
        let source = self.source.replacen(own, section, 1);
        let pipelines = self
            .build(device, &source)
            .map_err(|e| format!("the shadow cascades cannot follow terrain.wgsl: {e}"))?;
        Ok(TerrainReload { source, pipelines })
    }

    /// Replaces the cascade pipelines with those of [`ShadowPass::prepare_terrain_reload`].
    pub(crate) fn commit_terrain_reload(&mut self, reload: TerrainReload) {
        self.commit(reload.source, reload.pipelines);
    }

    /// The cascade pipelines for `source`, built without replacing the current ones; `None`
    /// before the first frame, when there are none to replace and the source is only compiled.
    fn build(&self, device: &wgpu::Device, source: &str) -> Result<Option<Pipelines>, String> {
        match &self.pipelines {
            Some(old) => Pipelines::new(
                device,
                &old.frame_layout,
                &self.pass_layout,
                source,
                self.unclipped,
                self.gate,
            )
            .map(Some),
            None => crate::check_shader(device, "shadow.wgsl", source).map(|()| None),
        }
    }

    fn commit(&mut self, source: String, pipelines: Option<Pipelines>) {
        if pipelines.is_some() {
            self.pipelines = pipelines;
        }
        self.source = source;
    }

    pub(crate) fn uniform(&self) -> &wgpu::Buffer {
        &self.uniform
    }

    pub(crate) fn maps(&self) -> &wgpu::TextureView {
        &self.maps.array
    }

    pub(crate) fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    pub(crate) fn far(&self) -> &wgpu::TextureView {
        &self.far
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }
}

/// A depth only pass into one layer, cleared to 1 (lit) unless `load`.
fn depth_pass<'a>(
    layer: &'a wgpu::TextureView,
    load: bool,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'a>>,
) -> wgpu::RenderPassDescriptor<'a> {
    wgpu::RenderPassDescriptor {
        label: Some("shadow cascade"),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: layer,
            depth_ops: Some(wgpu::Operations {
                load: if load {
                    wgpu::LoadOp::Load
                } else {
                    wgpu::LoadOp::Clear(1.0)
                },
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes,
        occlusion_query_set: None,
        multiview_mask: None,
    }
}

/// The cascade pipeline and the measurement gate's, with the terrain's frame layout at group 0.
struct Pipelines {
    frame_layout: wgpu::BindGroupLayout,
    /// Front face culling, see the module documentation.
    cascade: wgpu::RenderPipeline,
    /// The measurement gate's variant ([`Gate`], back face culling without one).
    gate: wgpu::RenderPipeline,
}

impl Pipelines {
    fn new(
        device: &wgpu::Device,
        frame_layout: &wgpu::BindGroupLayout,
        pass_layout: &wgpu::BindGroupLayout,
        source: &str,
        unclipped: bool,
        gate: Option<Gate>,
    ) -> Result<Self, String> {
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow cascade"),
            bind_group_layouts: &[Some(frame_layout), Some(pass_layout)],
            immediate_size: 0,
        });
        let (cascade, gate) = build_pipelines(
            device,
            &layout,
            source,
            unclipped,
            gate.unwrap_or(Gate::Back),
        )?;
        Ok(Self {
            frame_layout: frame_layout.clone(),
            cascade,
            gate,
        })
    }
}

/// Builds the cascade pipeline and the gate's inside one validation error scope, so a bad edit
/// keeps both previous pipelines.
fn build_pipelines(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    source: &str,
    unclipped: bool,
    gate: Gate,
) -> Result<(wgpu::RenderPipeline, wgpu::RenderPipeline), String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("shadow.wgsl"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    let pancake = if unclipped { 0.0 } else { 1.0 };
    let pipeline = |label, cull_mode, vertex_only: bool| {
        let constants = [
            ("PANCAKE", pancake),
            ("GATE_VERTEX_ONLY", f64::from(u8::from(vertex_only))),
        ];
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(cull_mode),
                unclipped_depth: unclipped,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SHADOW_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        })
    };
    let cascade = pipeline("shadow cascade", wgpu::Face::Front, false);
    let gate = match gate {
        Gate::Back => pipeline("shadow gate", wgpu::Face::Back, false),
        Gate::Front => pipeline("shadow gate", wgpu::Face::Front, false),
        Gate::VertexOnly => pipeline("shadow gate", wgpu::Face::Back, true),
    };
    // wgpu-core resolves error scopes synchronously on native, so this returns immediately.
    match pollster::block_on(scope.pop()) {
        None => Ok((cascade, gate)),
        Some(error) => Err(error.to_string()),
    }
}

#[cfg(test)]
mod tests;
