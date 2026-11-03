// Half resolution ground truth ambient occlusion (D40) after Jimenez et al. 2016, "Practical
// Realtime Strategies for Accurate Indirect Occlusion",
// https://www.activision.com/cdn/research/Practical_Real_Time_Strategies_for_Accurate_Indirect_Occlusion_NEW%20VERSION_COLOR.pdf
//
// Ported from XeGTAO 1.30 (`Source/Rendering/Shaders/XeGTAO.hlsli` and `XeGTAO.h`,
// https://github.com/GameTechDev/XeGTAO): the depth MIP filter, the edges and their packing, the
// main pass (Algorithm 1 of the paper with XeGTAO's falloff, radius multiplier and mip choice)
// and the edge aware denoiser. The notice of the original:
//
//   MIT License
//
//   Copyright (C) 2016-2021, Intel Corporation
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this
//   software and associated documentation files (the "Software"), to deal in the Software
//   without restriction, including without limitation the rights to use, copy, modify, merge,
//   publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
//   to whom the Software is furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all copies or
//   substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
//   INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
//   PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
//   FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
//   OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
//   DEALINGS IN THE SOFTWARE.
//
// Changed from XeGTAO: everything runs at half resolution, where a texel stands for the top left
// pixel of its 2 x 2 quad (its depth, normal and screen position), so the lighting's upsample
// (`ao_sample.wgsl`) finds an exact match at every even pixel; depths are reverse-Z with an
// infinite far plane (D4) and stored in f32; the normal comes from the G-buffer (body fixed axes)
// rotated into the view; two slices of two steps per side (XeGTAO Medium); slices spaced evenly
// about the view vector instead of in screen angle; the exact acos; an angle bias against
// samples on the centre's tangent plane; the final power calibrated against the analytic
// visibility of an inside corner at two by two (`FINAL_POWER`); the screen radius clamped near the
// camera; the occlusion faded out to none by `LightingParams::ao_fade_m`, texels beyond the fade
// skipping the search; slice and step noise interleaved over 3 x 3 texels with no temporal
// index (there is no TAA before M8), so the pattern is stable frame to frame; two denoise passes
// (XeGTAO's "medium", a 5 x 5 footprint), the first an even 3 x 3, the last also writing each
// texel's distance from the camera for the bilateral upsample.
//
// Passes, in order (`crates/vx_render/src/ao.rs`): `prefilter` (compute, view depth with four
// mips), `gtao_fs` (visibility and edges), `denoise_fs` and `denoise_final_fs`. View space here
// is XeGTAO's: x right, y up, z forward (left handed), positions camera relative in metres.

struct AoView {
    // Columns: the camera's right, up and forward axes in body fixed axes, so `n * axes` is a
    // body fixed vector in the view space.
    axes: mat3x3<f32>,
    // xy: full resolution size in pixels. zw: half resolution size.
    size: vec4<f32>,
    // View x and y per unit view depth from the full resolution uv (0 to 1, y down):
    // `xy * uv + zw`.
    ndc_to_view: vec4<f32>,
    // x: near plane in metres, so view depth is `near / depth`. y: effect radius in metres.
    // z, w: distances from the camera where the fade to no occlusion starts and ends.
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> ao: AoView;

// Prefilter inputs and outputs.
@group(1) @binding(0) var depth_full: texture_depth_2d;
@group(1) @binding(1) var depth_mip0: texture_storage_2d<r32float, write>;
@group(1) @binding(2) var depth_mip1: texture_storage_2d<r32float, write>;
@group(1) @binding(3) var depth_mip2: texture_storage_2d<r32float, write>;
@group(1) @binding(4) var depth_mip3: texture_storage_2d<r32float, write>;

// Main pass inputs: the view depth mips and the full resolution G-buffer normal.
@group(2) @binding(0) var gtao_depth: texture_2d<f32>;
@group(2) @binding(1) var normal_full: texture_2d<f32>;
// Nearest, clamped to the edge: `textureGather` reads a texel's 2 x 2 neighbourhoods in one
// instruction (XeGTAO's `GatherRed`).
@group(2) @binding(2) var gtao_gather: sampler;

// Denoise inputs: the visibility to filter, the edges, and the view depth for the distance.
@group(3) @binding(0) var denoise_ao: texture_2d<f32>;
@group(3) @binding(1) var denoise_edges: texture_2d<f32>;
@group(3) @binding(2) var denoise_depth: texture_2d<f32>;
@group(3) @binding(3) var denoise_gather: sampler;

const PI: f32 = 3.141592653589793;
const HALF_PI: f32 = 1.5707963267948966;

// Two slices of two steps per side (D40).
const SLICES: u32 = 2u;
const STEPS: u32 = 2u;
// XeGTAO's auto tuned defaults (`XeGTAO.h`): occluders fade out over the outer 0.615 of the
// radius, and the radius is 1.457 times the world radius so the falloff matches a hard radius
// on average; samples gather towards the centre with a power of 2 (in `gtao_fs`).
const FALLOFF_RANGE: f32 = 0.615;
const RADIUS_MULTIPLIER: f32 = 1.457;
// Power on each texel's visibility. Two steps per side find a crease's horizon less often than
// XeGTAO's three, so the result is lighter than the true cosine weighted visibility; 2.0 matches
// the analytic visibility of a floor beside a wall within 0.08 from the crease to 1 m out (the
// corner test in `crates/vx_render/src/ao/tests.rs`), where XeGTAO tuned 2.2 at three by three
// against ray traced references. Planes keep visibility 1.
const FINAL_POWER: f32 = 2.0;
// Offsets in pixels from which XeGTAO's mip choice, `round(log2(length) - 3.3)` clamped to the
// four mips, reads mips 1, 2 and 3: 2^3.8, 2^4.8 and 2^5.8.
const MIP1_PX: f32 = 13.929;
const MIP2_PX: f32 = 27.858;
const MIP3_PX: f32 = 55.715;
// Samples rising less than this sine of an angle above the tangent plane are faded out (about 6
// degrees).
const ANGLE_BIAS: f32 = 0.1;
// Offsets under about a pixel are pushed out to it, so the centre texel is never sampled.
const PIXEL_TOO_CLOSE: f32 = 1.3;
// The raw visibility of a texel overshoots 1 before the denoise averages it out, so the
// intermediates hold it divided by this (`XE_GTAO_OCCLUSION_TERM_SCALE`).
const TERM_SCALE: f32 = 1.5;
// Largest screen radius in half resolution pixels. Closer than about 5.3 m at a 60 degree view at
// 1080p (the 2.9 m sampling radius of the 2 m default) the world radius shrinks to fit, which
// bounds the texture footprint of the search.
const MAX_RADIUS_PX: f32 = 256.0;
// View depth of the sky and of anything farther: finite, so no infinity reaches a length.
const MAX_VIEW_Z: f32 = 1.0e7;
// Largest distance the f16 distance channel of the final target holds.
const MAX_STORED_DISTANCE_M: f32 = 60000.0;
// Denoise weights (`XeGTAO_Denoise`): the centre and diagonal weights of the last pass, and the
// leak through texels with three or four edges. The first pass weighs the nine texels of a flat
// region alike (centre 1, diagonals 0.5 of two edge products), so it averages the nine slice
// rotations of the interleave exactly where XeGTAO's (a fifth of 1.2 and 0.425) leave about 1 %.
const DENOISE_BLUR_BETA: f32 = 1.2;
const DIAGONAL_WEIGHT: f32 = 0.425;
const FIRST_CENTRE_WEIGHT: f32 = 1.0;
const FIRST_DIAGONAL_WEIGHT: f32 = 0.5;
const LEAK_THRESHOLD: f32 = 2.5;
const LEAK_STRENGTH: f32 = 0.5;

// View depth from a reverse-Z depth with an infinite far plane: `depth = near / z` (D4).
fn view_z(depth: f32) -> f32 {
    return min(ao.params.x / max(depth, 1.0e-30), MAX_VIEW_Z);
}

// View space position of the pixel a half resolution texel stands for (its quad's top left
// pixel), at view depth `z`. `texel` may lie off screen.
fn view_position(texel: vec2<f32>, z: f32) -> vec3<f32> {
    let uv = (2.0 * texel + 0.5) / ao.size.xy;
    return vec3<f32>((ao.ndc_to_view.xy * uv + ao.ndc_to_view.zw) * z, z);
}

// Weighted average of four view depths that leans to the farthest (`XeGTAO_DepthMIPFilter`), so
// coarse mips do not invent occluders from foreground fragments.
fn mip_filter(d0: f32, d1: f32, d2: f32, d3: f32) -> f32 {
    let far = max(max(d0, d1), max(d2, d3));
    let radius = 0.75 * ao.params.y * RADIUS_MULTIPLIER;
    let falloff_range = FALLOFF_RANGE * radius;
    let falloff_from = radius * (1.0 - FALLOFF_RANGE);
    let falloff_mul = -1.0 / falloff_range;
    let falloff_add = falloff_from / falloff_range + 1.0;
    let w = saturate((vec4<f32>(far) - vec4<f32>(d0, d1, d2, d3)) * falloff_mul + falloff_add);
    return dot(w, vec4<f32>(d0, d1, d2, d3)) / (w.x + w.y + w.z + w.w);
}

var<workgroup> scratch: array<array<f32, 8>, 8>;

// One invocation per half resolution texel; a workgroup of 8 x 8 writes 8 x 8 texels of mip 0
// and the matching 4 x 4, 2 x 2 and 1 x 1 of mips 1 to 3. Every invocation reaches every
// barrier; stores outside a mip are skipped explicitly.
@compute @workgroup_size(8, 8)
fn prefilter(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let full = vec2<i32>(textureDimensions(depth_full));
    let source = min(vec2<i32>(id.xy) * 2, full - 1);
    let z0 = view_z(textureLoad(depth_full, source, 0));
    if all(id.xy < textureDimensions(depth_mip0)) {
        textureStore(depth_mip0, id.xy, vec4<f32>(z0, 0.0, 0.0, 0.0));
    }
    let x = local.x;
    let y = local.y;
    scratch[x][y] = z0;
    workgroupBarrier();

    if x % 2u == 0u && y % 2u == 0u {
        let z1 = mip_filter(scratch[x][y], scratch[x + 1u][y], scratch[x][y + 1u], scratch[x + 1u][y + 1u]);
        let c = id.xy / 2u;
        if all(c < textureDimensions(depth_mip1)) {
            textureStore(depth_mip1, c, vec4<f32>(z1, 0.0, 0.0, 0.0));
        }
        scratch[x][y] = z1;
    }
    workgroupBarrier();

    if x % 4u == 0u && y % 4u == 0u {
        let z2 = mip_filter(scratch[x][y], scratch[x + 2u][y], scratch[x][y + 2u], scratch[x + 2u][y + 2u]);
        let c = id.xy / 4u;
        if all(c < textureDimensions(depth_mip2)) {
            textureStore(depth_mip2, c, vec4<f32>(z2, 0.0, 0.0, 0.0));
        }
        scratch[x][y] = z2;
    }
    workgroupBarrier();

    if x == 0u && y == 0u {
        let z3 = mip_filter(scratch[0][0], scratch[4][0], scratch[0][4], scratch[4][4]);
        let c = id.xy / 8u;
        if all(c < textureDimensions(depth_mip3)) {
            textureStore(depth_mip3, c, vec4<f32>(z3, 0.0, 0.0, 0.0));
        }
    }
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

// The last texel of each half resolution target, and of mip `mip` of the view depth, from the
// uniform rather than a texture query per load.
fn last_texel(mip: u32) -> vec2<i32> {
    return max(vec2<i32>(ao.size.zw) >> vec2<u32>(mip), vec2<i32>(1)) - 1;
}

fn gtao_z(texel: vec2<i32>, mip: u32) -> f32 {
    return textureLoad(gtao_depth, clamp(texel, vec2<i32>(0), last_texel(mip)), i32(mip)).x;
}

// 1 where the neighbour on that side (left, right, top, bottom) continues the surface, 0 across
// a depth edge; planar slopes are tolerated (`XeGTAO_CalculateEdges`).
fn calculate_edges(centre: f32, left: f32, right: f32, top: f32, bottom: f32) -> vec4<f32> {
    var edges = vec4<f32>(left, right, top, bottom) - centre;
    let slope_lr = (edges.y - edges.x) * 0.5;
    let slope_tb = (edges.w - edges.z) * 0.5;
    let adjusted = edges + vec4<f32>(slope_lr, -slope_lr, slope_tb, -slope_tb);
    edges = min(abs(edges), abs(adjusted));
    return saturate(1.25 - edges / (centre * 0.011));
}

// Two bits per edge, left in the high bits (`XeGTAO_PackEdges`).
fn pack_edges(edges: vec4<f32>) -> f32 {
    let q = round(saturate(edges) * 2.9);
    return dot(q, vec4<f32>(64.0, 16.0, 4.0, 1.0) / 255.0);
}

fn unpack_edges(packed: f32) -> vec4<f32> {
    let p = u32(packed * 255.5);
    return saturate(vec4<f32>(
        f32((p >> 6u) & 3u),
        f32((p >> 4u) & 3u),
        f32((p >> 2u) & 3u),
        f32(p & 3u),
    ) / 3.0);
}

// Slice and step noise per texel, interleaved over 3 x 3 texels: every 3 x 3 window holds each
// of nine slice rotations and nine step offsets once, so the first 3 x 3 denoise pass averages 18
// evenly spaced slice directions over a flat surface. Each row holds rotations a third of the
// range apart, so where depth edges cut the denoise to rows (ground seen at a grazing angle,
// where two slices alone err by up to 18 %) a row still averages six evenly spaced directions.
// Replaces XeGTAO's Hilbert curve R2 sequence, which needs TAA to average out; no temporal
// index, so the pattern is stable frame to frame.
fn spatial_noise(texel: vec2<u32>) -> vec2<f32> {
    let i = texel % vec2<u32>(3u);
    let slice = 3u * i.x + i.y;
    let step = 3u * ((i.x + i.y) % 3u) + (i.y + 1u) % 3u;
    return (vec2<f32>(f32(slice), f32(step)) + 0.5) / 9.0;
}

// acos clamped to its domain. XeGTAO's polynomial (`XeGTAO_FastACos`) errs by up to 0.008 rad,
// which the final power turns into a 1 % darkening of planes.
fn safe_acos(v: f32) -> f32 {
    return acos(clamp(v, -1.0, 1.0));
}

struct GtaoOut {
    // Visibility divided by `TERM_SCALE`.
    @location(0) visibility: f32,
    // The packed edges of `calculate_edges`.
    @location(1) edges: f32,
};

@fragment
fn gtao_fs(@builtin(position) frag: vec4<f32>) -> GtaoOut {
    let texel = vec2<i32>(frag.xy);
    let centre_texel = vec2<f32>(texel);
    var out: GtaoOut;
    out.visibility = 1.0 / TERM_SCALE;
    out.edges = 1.0;

    // Gathers at the texel's top left and bottom right corners: (left, centre, top, top left)
    // and (bottom, bottom right, right, centre).
    let inv_half = 1.0 / ao.size.zw;
    let upper = textureGather(0, gtao_depth, gtao_gather, centre_texel * inv_half);
    let lower = textureGather(0, gtao_depth, gtao_gather, (centre_texel + 1.0) * inv_half);
    let z_raw = upper.y;
    let distance = length(view_position(centre_texel, z_raw));
    let fade = smoothstep(ao.params.z, ao.params.w, distance);
    if fade >= 1.0 {
        return out;
    }
    let n_world = textureLoad(normal_full, texel * 2, 0).xyz;
    if dot(n_world, n_world) < 0.25 {
        return out;
    }
    let n = normalize(n_world * ao.axes);

    out.edges = pack_edges(calculate_edges(z_raw, upper.x, lower.z, upper.z, lower.x));

    // The centre moves slightly towards the camera against depth imprecision (XeGTAO's value for
    // f32 depths).
    let z = z_raw * 0.99999;
    let centre = view_position(centre_texel, z);
    let v = normalize(-centre);

    // View size of a half resolution pixel at the centre's depth, and the radius in pixels.
    let pixel_m = z * ao.ndc_to_view.x * 2.0 / ao.size.x;
    var radius = ao.params.y * RADIUS_MULTIPLIER;
    var radius_px = radius / pixel_m;
    if radius_px > MAX_RADIUS_PX {
        radius_px = MAX_RADIUS_PX;
        radius = MAX_RADIUS_PX * pixel_m;
    }
    let falloff_range = FALLOFF_RANGE * radius;
    let falloff_from = radius * (1.0 - FALLOFF_RANGE);
    let falloff_slope = 1.0 / falloff_range;
    let falloff_add = falloff_from / falloff_range + 1.0;

    // Fades out the occlusion of radii under ten pixels (XeGTAO).
    var visibility = saturate((10.0 - radius_px) / 100.0) * 0.5;
    let min_s = PIXEL_TOO_CLOSE / radius_px;
    let noise = spatial_noise(vec2<u32>(texel));
    let last = vec2<f32>(last_texel(0u));

    // Slices are spaced evenly in rotation about the view vector, as the paper's integral is,
    // rather than in screen angle as in XeGTAO: off axis the two differ, and screen spaced slices
    // read a plane 40 degrees off axis as 3 % occluded (XeGTAO's 5 % lift of the projected
    // normal's length against "over darkening on high slopes" answers that bias, so it is
    // dropped). `e1` and `e2` span the plane normal to the view vector; the rotation advances by
    // `PI / SLICES` per slice.
    let e1 = normalize(vec3<f32>(1.0, 0.0, 0.0) - v.x * v);
    let e2 = cross(v, e1);
    let start = noise.x * PI / f32(SLICES);
    var rotation = vec2<f32>(cos(start), sin(start));
    let advance = vec2<f32>(cos(PI / f32(SLICES)), sin(PI / f32(SLICES)));
    for (var slice = 0u; slice < SLICES; slice++) {
        // Lines 5 to 15 of Algorithm 1: the slice direction, its plane and the normal's angle in
        // it. The slice plane holds the eye, so it meets the screen in a line through the pixel
        // along the screen direction of `ortho`, normal to (N.x, N.y) for the plane's normal N.
        let ortho = rotation.x * e1 + rotation.y * e2;
        rotation = vec2<f32>(
            rotation.x * advance.x - rotation.y * advance.y,
            rotation.x * advance.y + rotation.y * advance.x,
        );
        let axis = cross(v, ortho);
        var screen = normalize(vec2<f32>(axis.y, -axis.x));
        screen *= select(-1.0, 1.0, dot(screen, ortho.xy) >= 0.0);
        let omega = vec2<f32>(screen.x, -screen.y) * radius_px;
        let projected = n - axis * dot(n, axis);
        let sign_n = select(-1.0, 1.0, dot(ortho, n) >= 0.0);
        let projected_len = length(projected);
        let cos_n = saturate(dot(n, v) / max(projected_len, 1.0e-6));
        let sin_n = sign_n * sqrt(1.0 - cos_n * cos_n);
        let angle_n = sign_n * safe_acos(cos_n);
        // The horizons of the tangent plane: cos(angle_n + PI / 2) and cos(angle_n - PI / 2).
        let low0 = -sin_n;
        let low1 = sin_n;
        var horizon0 = low0;
        var horizon1 = low1;

        for (var step = 0u; step < STEPS; step++) {
            let step_noise = fract(noise.y + f32(slice + step * STEPS) * 0.6180339887498949);
            var s = (f32(step) + step_noise) / f32(STEPS);
            s = s * s + min_s;
            // The mip that XeGTAO's point sampling at `log2(length) - 3.3` picks.
            let length_px = s * radius_px;
            let mip = u32(length_px >= MIP1_PX) + u32(length_px >= MIP2_PX) + u32(length_px >= MIP3_PX);
            // Snapped to texel centres so the direction matches the depth read.
            let offset = round(s * omega);
            let t0 = centre_texel + offset;
            let t1 = centre_texel - offset;
            let z0 = gtao_z(vec2<i32>(t0) >> vec2<u32>(mip), mip);
            let z1 = gtao_z(vec2<i32>(t1) >> vec2<u32>(mip), mip);
            let delta0 = view_position(t0, z0) - centre;
            let delta1 = view_position(t1, z1) - centre;
            let inv0 = inverseSqrt(max(dot(delta0, delta0), 1.0e-12));
            let inv1 = inverseSqrt(max(dot(delta1, delta1), 1.0e-12));
            // Samples beyond the radius fall back to the low horizon (section 4.3 of the paper,
            // with XeGTAO's falloff), and so do samples within `ANGLE_BIAS` of the tangent plane
            // (the angle bias of Bavoil and Sainz 2008, "Image-Space Horizon-Based Ambient
            // Occlusion"): a sample on a plane but off the slice after the snap, or on terrain
            // whose interpolated vertex normal tilts from its triangles, is no occluder. So is a
            // sample off the screen: the clamped load returns the edge's depth, which on ground
            // receding past the edge stands above the ground and darkened a band along it.
            let on0 = f32(all(t0 >= vec2<f32>(0.0)) && all(t0 <= last));
            let on1 = f32(all(t1 >= vec2<f32>(0.0)) && all(t1 <= last));
            let weight0 = on0 * saturate(falloff_add - falloff_slope / inv0) * saturate(dot(delta0, n) * inv0 / ANGLE_BIAS);
            let weight1 = on1 * saturate(falloff_add - falloff_slope / inv1) * saturate(dot(delta1, n) * inv1 / ANGLE_BIAS);
            horizon0 = max(horizon0, mix(low0, dot(delta0, v) * inv0, weight0));
            horizon1 = max(horizon1, mix(low1, dot(delta1, v) * inv1, weight1));
        }

        // Line 27: the cosine weighted arcs between the two horizons, with
        // `cos(2 h - n) = cos(2 h) cos(n) + sin(2 h) sin(n)` from the horizon cosines.
        let h0 = -safe_acos(horizon1);
        let h1 = safe_acos(horizon0);
        let sin_h0 = -sqrt(saturate(1.0 - horizon1 * horizon1));
        let sin_h1 = sqrt(saturate(1.0 - horizon0 * horizon0));
        let cos_2h0_n = (2.0 * horizon1 * horizon1 - 1.0) * cos_n + 2.0 * sin_h0 * horizon1 * sin_n;
        let cos_2h1_n = (2.0 * horizon0 * horizon0 - 1.0) * cos_n + 2.0 * sin_h1 * horizon0 * sin_n;
        let arc0 = (cos_n + 2.0 * h0 * sin_n - cos_2h0_n) / 4.0;
        let arc1 = (cos_n + 2.0 * h1 * sin_n - cos_2h1_n) / 4.0;
        visibility += projected_len * (arc0 + arc1);
    }
    visibility = max(pow(max(visibility / f32(SLICES), 0.0), FINAL_POWER), 0.03);
    visibility = mix(visibility, 1.0, fade);
    out.visibility = saturate(visibility / TERM_SCALE);
    return out;
}

// The 3 x 3 edge aware filter of `XeGTAO_Denoise`, one texel per invocation, with the centre's
// weight `blur` and the diagonals' weight `diagonal`. Gathers at the texel's four corners read
// the 3 x 3 neighbourhood: each returns (bottom left, bottom right, top right, top left) of the
// 2 x 2 texels around its corner.
fn denoise(texel: vec2<i32>, blur: f32, diagonal: f32) -> f32 {
    let c = vec2<f32>(texel);
    let inv_half = 1.0 / ao.size.zw;
    let tl = c * inv_half;
    let br = (c + 1.0) * inv_half;
    let tr = vec2<f32>(c.x + 1.0, c.y) * inv_half;
    let bl = vec2<f32>(c.x, c.y + 1.0) * inv_half;
    // (left, centre, top, top left) and (bottom, bottom right, right, centre).
    let edges_upper = textureGather(0, denoise_edges, denoise_gather, tl);
    let edges_lower = textureGather(0, denoise_edges, denoise_gather, br);
    let ao_upper = textureGather(0, denoise_ao, denoise_gather, tl);
    let ao_lower = textureGather(0, denoise_ao, denoise_gather, br);
    // (centre, right, top right, top) and (bottom left, bottom, centre, left).
    let ao_right = textureGather(0, denoise_ao, denoise_gather, tr);
    let ao_left = textureGather(0, denoise_ao, denoise_gather, bl);

    let edges_l = unpack_edges(edges_upper.x);
    let edges_r = unpack_edges(edges_lower.z);
    let edges_t = unpack_edges(edges_upper.z);
    let edges_b = unpack_edges(edges_lower.x);
    // Edges are made symmetric: a neighbour's edge towards this texel counts too.
    var edges = unpack_edges(edges_upper.y) * vec4<f32>(edges_l.y, edges_r.x, edges_t.w, edges_b.z);
    let edginess = saturate(4.0 - LEAK_THRESHOLD - dot(edges, vec4<f32>(1.0))) / (4.0 - LEAK_THRESHOLD) * LEAK_STRENGTH;
    edges = saturate(edges + edginess);
    let w_tl = diagonal * (edges.x * edges_l.z + edges.z * edges_t.x);
    let w_tr = diagonal * (edges.z * edges_t.y + edges.y * edges_r.z);
    let w_bl = diagonal * (edges.w * edges_b.x + edges.x * edges_l.w);
    let w_br = diagonal * (edges.y * edges_r.w + edges.w * edges_b.y);

    var sum = blur * ao_upper.y;
    var weight = blur;
    sum += edges.x * ao_upper.x + edges.y * ao_lower.z + edges.z * ao_upper.z + edges.w * ao_lower.x;
    weight += edges.x + edges.y + edges.z + edges.w;
    sum += w_tl * ao_upper.w + w_tr * ao_right.z + w_bl * ao_left.x + w_br * ao_lower.y;
    weight += w_tl + w_tr + w_bl + w_br;
    return sum / weight;
}

// The first denoise pass, an even 3 x 3 over connected texels.
@fragment
fn denoise_fs(@builtin(position) frag: vec4<f32>) -> @location(0) f32 {
    return denoise(vec2<i32>(frag.xy), FIRST_CENTRE_WEIGHT, FIRST_DIAGONAL_WEIGHT);
}

// The last denoise pass into the target the lighting reads: r the visibility from 0 (occluded)
// to 1, g the texel's distance from the camera in metres for the bilateral upsample.
@fragment
fn denoise_final_fs(@builtin(position) frag: vec4<f32>) -> @location(0) vec2<f32> {
    let texel = vec2<i32>(frag.xy);
    let visibility = saturate(denoise(texel, DENOISE_BLUR_BETA, DIAGONAL_WEIGHT) * TERM_SCALE);
    let z = textureLoad(denoise_depth, clamp(texel, vec2<i32>(0), last_texel(0u)), 0).x;
    let distance = min(length(view_position(vec2<f32>(texel), z)), MAX_STORED_DISTANCE_M);
    return vec2<f32>(visibility, distance);
}
