// Deferred lighting, the water and the sky (D25, D42). The last part of the lighting module,
// which is `atmosphere.wgsl`, `shadow_sample.wgsl`, `air.wgsl`, `ao_sample.wgsl`, `night.wgsl`,
// `water.wgsl` and this file in that order (`crates/vx_render/src/lighting.rs`); it uses their structs,
// bindings and functions, and calls the hooks the appended modules own: `sun_visibility`
// (shadows, D37), `ao_at` (ambient occlusion, D40), `star_radiance` and `moon_light` (the night,
// D43), and the water's `find_water`, `shade_water` and `under_water` (D42). Writes radiance per
// pixel into the HDR target in the units of the sun's illuminance (a white Lambert surface facing
// a sun of illuminance 1 above the atmosphere has radiance 1 / pi), times the previous frame's
// exposure (`exposure.pre`, D41); the tonemap pass applies the rest of the exposure.
//
// Per pixel: depth 0 (reverse-Z, infinite far plane) is the sky from the sky view LUT, with the
// sun disc, the moon, the stars and the night floor. Anything else is terrain, shaded with the
// material model of D39 from the G-buffer (albedo and GGX roughness, normal and cavity): the sun
// and the moon through a Lambert diffuse and a GGX specular lobe, the sun through the
// transmittance at the pixel's altitude and sun angle; the directional sky ambient (the sky SH's
// shape scaled by the irradiance LUT for the sun plus the moon by its weight, D43), the ground
// bounce and the specular sky ambient, all three under the ambient occlusion and the cavity; the
// night floor; and a wet band just above the water. Where the pixel lies under the water the
// water surface is shaded over the terrain radiance, and the aerial perspective from the froxel
// volume is applied once, at the water surface or the terrain. A per pixel march replaces the
// LUTs where they fall short: surfaces beyond the froxel range, and from outside the atmosphere
// a planet small on screen (a sharp limb over few pixels) and the rim of the froxels. Positions
// are camera relative (D4); the camera's position relative to the planet centre comes from the
// uniform.
//
// Group 3 (frozen at the M4 interface commit): 0 shadow array, 1 its comparison sampler, 2 far
// shadow map, 3 AO, 4 water uniform, 5 river depth, 6 water level map, 7 its sampler, 8 wave
// pattern, 9 its sampler, 10 star buckets, 11 shadow uniform; M4.6 adds 12 the river attribute
// target and 14 the river look palette (water.wgsl), M5 16 the ships' shadow maps and 17 their
// uniform (shadow_sample.wgsl).

@group(2) @binding(0) var irradiance_lut: texture_2d<f32>;
@group(2) @binding(1) var sky_view_lut: texture_2d<f32>;
@group(2) @binding(2) var aerial_lut: texture_3d<f32>;
@group(2) @binding(3) var albedo_tex: texture_2d<f32>;
@group(2) @binding(4) var normal_tex: texture_2d<f32>;
@group(2) @binding(5) var depth_tex: texture_depth_2d;
@group(2) @binding(6) var<storage, read> sky_sh: SkySh;
// The half resolution low frequency terms of `fs_ambient` (D39, D40, D44 as amended), three layers
// of Rgba16Float, each texel standing for the top left pixel of its 2 x 2 quad as the AO target
// does: 0 the sky ambient (rgb, under the AO, per unit albedo over pi) and the texel's distance
// from the camera in metres (a), 1 the specular sky ambient (rgb) and the aerial perspective's
// grey transmittance (a), 2 its in-scattering (rgb) and the share of the shadow light the clouds
// let through (a, D60); rgb of layers 0 to 2 are pre-exposed (times `exposure.pre`)
// so the night's small values keep f16 precision. Bound to a 1 x 1 dummy while `fs_ambient`
// itself renders into it.
@group(2) @binding(7) var ambient_tex: texture_2d_array<f32>;
// The half resolution clouds of `fs_clouds_half`, a 1 x 1 dummy while it renders them.
@group(2) @binding(10) var cloud_tex: texture_2d<f32>;

// Whether `fs_main` reads the low frequency terms from `ambient_tex` (the half resolution
// lighting, true) or computes them per pixel (false, the image of the M4 lighting bit for bit).
// Set per pipeline by `LightingPass`.
override SPLIT_LIGHTING: bool = false;

// Steps of the per pixel march; uniform from outside the atmosphere, quadratic from inside.
const VIEW_STEPS: f32 = 24.0;
// Linear limb darkening coefficient of the sun disc (about 0.6 for the Sun in the visible).
const LIMB_DARKENING: f32 = 0.6;
// Largest value written to the f16 HDR target (65504 is the largest finite f16), so a sun disc
// under a high pre-exposure never stores an infinity for bloom to spread (D41).
const HDR_MAX: f32 = 60000.0;
// Factor on the radiance of the bottom under the water below which the terrain behind the water
// is not shaded at all: under a tenth of an f16 step of the water's own radiance.
const THROUGH_MIN: f32 = 1.0e-4;
// Fresnel reflectance at normal incidence of every terrain material, a dielectric (Karis 2013).
const F0_DIELECTRIC: f32 = 0.04;
// Smallest GGX alpha (roughness squared), so a perfectly smooth value never divides by zero.
const MIN_ALPHA: f32 = 0.002;
// The wet band (D39): terrain up to this height above the local water level is wet, fully in the
// lower half, darkened to this share of its albedo and as smooth as this roughness.
const WET_BAND_M: f32 = 1.0;
const WET_ALBEDO: f32 = 0.7;
const WET_ROUGHNESS: f32 = 0.3;
// The specular sky ambient samples the sky view LUT along the reflected ray for surfaces under
// the first roughness, the mean sky over the reflected hemisphere above the second, a blend
// between (the LUT is the sharp sky; rough lobes see its cosine weighted mean).
const SHARP_REFLECTION_BELOW: f32 = 0.2;
const MEAN_REFLECTION_ABOVE: f32 = 0.7;
// Below this luminance the sky SH counts as not written yet (zeros until the sky SH pass runs).
const SH_MIN: f32 = 1.0e-12;
// The sky SH holds the sky seen from the camera, which stands for the sky over the terrain only
// while the camera is low: by 3 km over the 600 km planet a sideways normal reads twice the
// ground's shape, by 20 km the irradiance from above turns negative in the L2 fit. The
// directional shape fades into the hemisphere weighting between these fractions of the
// atmosphere's height (D39).
const DIRECTIONAL_SKY_BELOW: f32 = 0.02;
const HEMISPHERE_SKY_ABOVE: f32 = 0.06;
// Floor of the SH's horizontal irradiance as a share of its mean over the sphere, and the
// largest shape, so no fit can divide by a value near zero. The ground's largest shape is about
// 2 (a vertical face towards a low sun).
const SH_HORIZONTAL_FLOOR: f32 = 0.1;
const SHAPE_MAX: f32 = 4.0;
// Share of the sun's light under which the moon's is dropped (see `surface_radiance`).
const MOON_NEGLIGIBLE: f32 = 1.0e-3;

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VertexOut {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out: VertexOut;
    out.clip = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

fn sky_irradiance(r: f32, mu_sun: f32) -> vec3<f32> {
    let clear = textureSampleLevel(irradiance_lut, lut_sampler, multi_scattering_uv(r, mu_sun), 0.0).rgb;
    // Under a closed deck its grey light replaces the sky's (D60).
    let deck = deck_over(r);
    if deck <= 0.0 {
        return clear;
    }
    return mix(clear, deck_irradiance(mu_sun), deck);
}

// Sky radiance per unit sun illuminance from the sun's sky view LUT (`sky_view_lookup` in
// atmosphere.wgsl, whose lookup tests pin it to the expression this function held before the
// twilight pair); the camera is inside the atmosphere.
fn sky_view_radiance(camera: vec3<f32>, dir: vec3<f32>, hits_ground: bool) -> vec3<f32> {
    return sky_view_lookup(sky_view_lut, camera, dir, frame.sun_direction.xyz, hits_ground);
}

// In-scattering per unit illuminance of the light towards `light` and the transmittance from the
// camera along `dir` for `t_limit` metres, entering the atmosphere first when the camera is above
// it.
fn march_view_towards(camera: vec3<f32>, dir: vec3<f32>, t_limit: f32, light: vec3<f32>) -> ScatteringResult {
    let entry = distance_to_atmosphere(camera, dir);
    if entry < 0.0 || entry >= t_limit {
        var none: ScatteringResult;
        none.luminance = vec3<f32>(0.0);
        none.transmittance = vec3<f32>(1.0);
        none.multi_scat_as_1 = vec3<f32>(0.0);
        return none;
    }
    let origin = camera + entry * dir;
    return integrate_scattering(origin, dir, light, t_limit - entry, VIEW_STEPS, entry == 0.0, false, true, false, view_ground_radius());
}

// `march_view_towards` the sun.
fn march_view(camera: vec3<f32>, dir: vec3<f32>, t_limit: f32) -> ScatteringResult {
    return march_view_towards(camera, dir, t_limit, frame.sun_direction.xyz);
}

// `march_view_towards` the sun and the light towards `second` in one march
// (`integrate_scattering_pair`), per unit illuminance of each.
fn march_view_pair(camera: vec3<f32>, dir: vec3<f32>, t_limit: f32, second: vec3<f32>) -> ScatteringPair {
    let entry = distance_to_atmosphere(camera, dir);
    if entry < 0.0 || entry >= t_limit {
        var none: ScatteringPair;
        none.sun = vec3<f32>(0.0);
        none.second = vec3<f32>(0.0);
        none.transmittance = vec3<f32>(1.0);
        return none;
    }
    let origin = camera + entry * dir;
    return integrate_scattering_pair(origin, dir, second, t_limit - entry, VIEW_STEPS, entry == 0.0, view_ground_radius());
}

// The march of `march_view_towards` for both lights at once, the illuminance applied:
// `integrate_scattering_lights` of atmosphere.wgsl (the sun's march plus the second light's by
// `second_light_weight`, D43), entering the atmosphere first when the camera is above it.
fn march_view_lights(camera: vec3<f32>, dir: vec3<f32>, t_limit: f32) -> ScatteringResult {
    let entry = distance_to_atmosphere(camera, dir);
    if entry < 0.0 || entry >= t_limit {
        var none: ScatteringResult;
        none.luminance = vec3<f32>(0.0);
        none.transmittance = vec3<f32>(1.0);
        none.multi_scat_as_1 = vec3<f32>(0.0);
        return none;
    }
    let origin = camera + entry * dir;
    return integrate_scattering_lights(origin, dir, t_limit - entry, VIEW_STEPS, entry == 0.0, view_ground_radius());
}

// The material of a surface point (D39).
struct SurfaceMaterial {
    albedo: vec3<f32>,
    // GGX perceptual roughness, 0 to 1; alpha is its square.
    roughness: f32,
    // Share of the ambient light the small scale hollows block, 0 for none.
    cavity: f32,
    // Whether the GGX lobe applies. Terrain under water reflects the water, not the sky or the
    // sun, and is seen through it, so it is shaded diffuse only, as is the ground fallback.
    glossy: bool,
    // Share of the night floor that reaches the surface: 1 but inside a ship.
    night: f32,
};

// The cavity and the side of a surface from the w of the G-buffer's normal.
struct Side {
    cavity: f32,
    // A face inside a room of a ship (D84), stored as its cavity plus 2: no water reaches it, and
    // the night floor only as far as it sees the outside.
    inside: bool,
};

// How a face inside a ship is seen. From outside, the water ends where the ray enters the rooms;
// the air counts over the whole way, whose part in the rooms is short. From within a room neither
// is in front of it.
struct RoomSight {
    // Share of the camera that is in a room of the same ship.
    aboard: f32,
    // Distance along the ray at which it enters the rooms.
    entry: f32,
};

// Metres a face may lie outside the box about its ship's rooms: a door slides that far.
const ROOM_MARGIN_M: f32 = 1.0;

// The sight along unit `dir` of an inside face at camera relative `pos`, `distance` metres away. A
// face of none of the ships is seen as one outside is.
fn room_sight(pos: vec3<f32>, dir: vec3<f32>, distance: f32) -> RoomSight {
    var out: RoomSight;
    out.aboard = 0.0;
    out.entry = distance;
    let count = min(u32(ship_shadow.aboard.x), 8u);
    for (var i = 0u; i < count; i++) {
        let box = ship_shadow.rooms[i];
        let scale = vec3<f32>(length(box.row0.xyz), length(box.row1.xyz), length(box.row2.xyz));
        let camera = vec3<f32>(box.row0.w, box.row1.w, box.row2.w);
        let at = vec3<f32>(dot(box.row0.xyz, pos), dot(box.row1.xyz, pos), dot(box.row2.xyz, pos)) + camera;
        if any(abs(at) > 1.0 + ROOM_MARGIN_M * scale) {
            continue;
        }
        out.aboard = select(0.0, ship_shadow.aboard.z, i == u32(ship_shadow.aboard.y));
        var along = vec3<f32>(dot(box.row0.xyz, dir), dot(box.row1.xyz, dir), dot(box.row2.xyz, dir));
        along = select(along, vec3<f32>(1.0e-6), abs(along) < vec3<f32>(1.0e-6));
        let a = (-1.0 - camera) / along;
        let b = (1.0 - camera) / along;
        let near = min(a, b);
        out.entry = clamp(max(near.x, max(near.y, near.z)), 0.0, distance);
        break;
    }
    return out;
}

fn side_of(w: f32) -> Side {
    var out: Side;
    out.inside = SHIPS && w >= 1.5;
    out.cavity = select(w, w - 2.0, out.inside);
    return out;
}

// Unit normal of the G-buffer's `stored` at `p` relative to the planet centre: the local up where
// none is stored. Next to pixels a dither discards, the Radeon 860M (RADV) loses the write of the
// normal, about one pixel in a billion, and a normalized zero would light it to the largest value,
// which the bloom spreads into a flash.
fn surface_normal(stored: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    if dot(stored, stored) < 0.25 {
        return normalize(p);
    }
    return normalize(stored);
}

// GGX normal distribution for the cosine `n_h` and alpha squared `a2` (Walter et al. 2007, as
// in Karis 2013, https://blog.selfshadow.com/publications/s2013-shading-course/karis/
// s2013_pbs_epic_notes_v2.pdf).
fn ggx_distribution(n_h: f32, a2: f32) -> f32 {
    let d = (n_h * a2 - n_h) * n_h + 1.0;
    return a2 / (PI * d * d);
}

// Smith's height correlated masking and shadowing for GGX divided by 4 n.v n.l, the visibility
// term (Heitz 2014, https://jcgt.org/published/0003/02/03/; the form of Lagarde and de Rousiers
// 2014, https://seblagarde.wordpress.com/wp-content/uploads/2015/07/
// course_notes_moving_frostbite_to_pbr_v32.pdf).
fn smith_visibility(n_v: f32, n_l: f32, a2: f32) -> f32 {
    let lambda_v = n_l * sqrt((n_v - n_v * a2) * n_v + a2);
    let lambda_l = n_v * sqrt((n_l - n_l * a2) * n_l + a2);
    return 0.5 / max(lambda_v + lambda_l, 1.0e-7);
}

// Schlick's approximation of the Fresnel reflectance at normal incidence `f0` for the cosine `c`.
fn fresnel_schlick(f0: f32, c: f32) -> f32 {
    let m = 1.0 - clamp(c, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (1.0 - f0) * (m2 * m2 * m);
}

// The GGX lobe without its Fresnel factor, D V, for unit normal `n`, view `v` and light `l`.
fn ggx_lobe(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32) -> f32 {
    let h = normalize(v + l);
    let a = max(roughness * roughness, MIN_ALPHA);
    let a2 = a * a;
    let n_v = max(dot(n, v), 1.0e-4);
    let n_l = max(dot(n, l), 0.0);
    return ggx_distribution(max(dot(n, h), 0.0), a2) * smith_visibility(n_v, n_l, a2);
}

struct Brdf {
    // Lambert: albedo / pi.
    diffuse: vec3<f32>,
    // GGX with Smith height correlated visibility and Schlick's Fresnel at F0 0.04.
    specular: f32,
};

// The BRDF of D39 for light from unit `l` seen from unit `v` (Karis 2013).
fn surface_brdf(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, m: SurfaceMaterial) -> Brdf {
    var out: Brdf;
    out.diffuse = m.albedo / PI;
    out.specular = ggx_lobe(n, v, l, m.roughness) * fresnel_schlick(F0_DIELECTRIC, dot(v, normalize(v + l)));
    return out;
}

// Radiance towards `v` from a light from `l` that gives the surface the irradiance `e` (the
// cosine with the normal included).
fn reflect_light(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, m: SurfaceMaterial, e: vec3<f32>) -> vec3<f32> {
    if !m.glossy {
        return m.albedo / PI * e;
    }
    let brdf = surface_brdf(n, v, l, m);
    return (brdf.diffuse + vec3<f32>(brdf.specular)) * e;
}

// The analytic environment BRDF of Lazarov 2013 (https://blog.selfshadow.com/publications/
// s2013-shading-course/lazarov/s2013_pbs_black_ops_2_notes.pdf) in Karis's fit to roughness
// (https://www.unrealengine.com/en-US/blog/physically-based-shading-on-mobile): the share of a
// uniform environment's radiance the GGX lobe reflects at the view cosine `n_v`.
fn env_brdf(f0: f32, roughness: f32, n_v: f32) -> f32 {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * n_v)) * r.x + r.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + ab.y;
}

// Specular occlusion from the ambient occlusion `ao` and the roughness (Lagarde and de Rousiers
// 2014, section 4.10.2).
fn specular_occlusion(n_v: f32, ao: f32, roughness: f32) -> f32 {
    return clamp(pow(n_v + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

// The sky SH's irradiance on surfaces facing unit `a`, `b` and `c` (D39), from one load of the
// coefficients. The coefficients are those of the sky radiance convolved with the clamped cosine
// (Ramamoorthi and Hanrahan 2001, https://cseweb.ucsd.edu/~ravir/papers/envmap/envmap.pdf), in
// body fixed axes and the real SH basis in band order (0, 0), (1, -1), (1, 0), (1, 1), (2, -2),
// (2, -1), (2, 0), (2, 1), (2, 2) with Y(1, -1) along y, Y(1, 0) along z and Y(1, 1) along x
// (Sloan 2008, "Stupid Spherical Harmonics Tricks"). Only ratios are used, so a common scale
// cancels. One unrolled evaluation for the three directions shares the nine loads and keeps the
// shader small (a loop over the coefficients measured 1.4 ms slower at 1080p on the M1).
struct ShTriple {
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
};

fn sh_irradiance3(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> ShTriple {
    let k = &sky_sh.coefficients;
    // Band 0, then band 1 (y, z, x), then band 2 (xy, yz, 3z^2 - 1, xz, x^2 - y^2), with each
    // basis constant folded into the direction's terms.
    let k0 = (*k)[0].rgb * 0.282095;
    let x = vec3<f32>(a.x, b.x, c.x);
    let y = vec3<f32>(a.y, b.y, c.y);
    let z = vec3<f32>(a.z, b.z, c.z);
    let b1 = 0.488603 * y;
    let b2 = 0.488603 * z;
    let b3 = 0.488603 * x;
    let b4 = 1.092548 * x * y;
    let b5 = 1.092548 * y * z;
    let b6 = 0.315392 * (3.0 * z * z - 1.0);
    let b7 = 1.092548 * x * z;
    let b8 = 0.546274 * (x * x - y * y);
    let k1 = (*k)[1].rgb;
    let k2 = (*k)[2].rgb;
    let k3 = (*k)[3].rgb;
    let k4 = (*k)[4].rgb;
    let k5 = (*k)[5].rgb;
    let k6 = (*k)[6].rgb;
    let k7 = (*k)[7].rgb;
    let k8 = (*k)[8].rgb;
    var out: ShTriple;
    out.a = k0 + k1 * b1.x + k2 * b2.x + k3 * b3.x + k4 * b4.x + k5 * b5.x + k6 * b6.x + k7 * b7.x + k8 * b8.x;
    out.b = k0 + k1 * b1.y + k2 * b2.y + k3 * b3.y + k4 * b4.y + k5 * b5.y + k6 * b6.y + k7 * b7.y + k8 * b8.y;
    out.c = k0 + k1 * b1.z + k2 * b2.z + k3 * b3.z + k4 * b4.z + k5 * b5.z + k6 * b6.z + k7 * b7.z + k8 * b8.z;
    return out;
}

// Rotates unit `v` by the rotation that takes unit `a` onto unit `b` (Rodrigues' formula in its
// half angle form, stable while the two are not opposite).
fn rotate_onto(v: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let k = cross(a, b);
    let c = dot(a, b);
    return v * c + cross(k, v) + k * (dot(k, v) / max(1.0 + c, 1.0e-4));
}

// What the sky ambient needs of the camera, the same for every pixel.
struct SkyFrame {
    // Unit up at the camera the sky view LUT and the sky SH were computed for.
    up: vec3<f32>,
    // The camera lifted onto the LUTs' ground, for the sky view LUT.
    lut_camera: vec3<f32>,
    // Whether the sky SH has been written (all zeros before the sky SH pass runs).
    sh: bool,
    // Share of the sky SH's directional shape against the hemisphere weighting, 1 near the
    // ground and 0 from `HEMISPHERE_SKY_ABOVE` up.
    directional: f32,
    // Share of the sharp sky view LUT in the specular sky: the LUT holds the sky seen from the
    // camera, which stands for the sky over the surface while the camera is low.
    sharp: f32,
};

fn sky_frame(lut_camera: vec3<f32>) -> SkyFrame {
    var out: SkyFrame;
    out.up = normalize(lut_camera);
    out.lut_camera = lut_camera;
    // A sky has a positive mean, so a zero first coefficient means the buffer is not written.
    out.sh = dot(sky_sh.coefficients[0].rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) > SH_MIN;
    let height = top_radius() - bottom_radius();
    let altitude = length(frame.camera.xyz) - bottom_radius();
    out.directional = 1.0 - smoothstep(DIRECTIONAL_SKY_BELOW * height, HEMISPHERE_SKY_ABOVE * height, altitude);
    out.sharp = 1.0 - smoothstep(REFLECTION_LUT_BELOW * height, REFLECTION_MEAN_ABOVE * height, altitude);
    return out;
}

// Sky irradiance on surfaces facing unit `n` and `r` at a point whose up is `up`, per unit of
// the irradiance on a horizontal surface there: the sky SH's shape `sh(d) / sh(up)` with the
// pixel's frame rotated onto the camera's (so a distant point sees its own zenith), blended by
// `sky.directional` into the hemisphere weighting `0.5 + 0.5 d.up` of M3, which is also the
// shape before the SH is written.
struct SkyShapes {
    n: vec3<f32>,
    r: vec3<f32>,
};

fn sky_shapes(n: vec3<f32>, r: vec3<f32>, up: vec3<f32>, sky: SkyFrame) -> SkyShapes {
    var out: SkyShapes;
    out.n = vec3<f32>(0.5 + 0.5 * dot(n, up));
    out.r = vec3<f32>(0.5 + 0.5 * dot(r, up));
    if sky.sh && sky.directional > 0.0 {
        // The horizontal irradiance is the same for every pixel, so the SH pass leaves it in the
        // w of the coefficients (marked by the w of the fourth); a buffer without it (a test
        // that writes the coefficients itself) is evaluated here.
        var e: ShTriple;
        if sky_sh.coefficients[3].w == 1.0 {
            let pair = sh_irradiance3(rotate_onto(n, up, sky.up), rotate_onto(r, up, sky.up), vec3<f32>(0.0, 0.0, 1.0));
            e.a = pair.a;
            e.b = pair.b;
            e.c = vec3<f32>(sky_sh.coefficients[0].w, sky_sh.coefficients[1].w, sky_sh.coefficients[2].w);
        } else {
            e = sh_irradiance3(rotate_onto(n, up, sky.up), rotate_onto(r, up, sky.up), sky.up);
        }
        let mean = sky_sh.coefficients[0].rgb * 0.282095;
        let horizontal = max(e.c, max(SH_HORIZONTAL_FLOOR * mean, vec3<f32>(SH_MIN)));
        out.n = mix(out.n, clamp(e.a / horizontal, vec3<f32>(0.0), vec3<f32>(SHAPE_MAX)), sky.directional);
        out.r = mix(out.r, clamp(e.b / horizontal, vec3<f32>(0.0), vec3<f32>(SHAPE_MAX)), sky.directional);
    }
    return out;
}

// Outgoing radiance towards unit `v` of a surface of material `m` at `p` (relative to the planet
// centre) with unit normal `n`: the sun through the atmosphere and the moon (D43), both times the
// shadow light's visibility `vis` (the sun by day and the moon by night; whichever is not the
// shadow light is negligible beside the other, so both take it), through the BRDF; the sky
// ambient with the sky's directional shape, the ground bounce on the lower hemisphere of the
// normal and the specular sky ambient, all three times the ambient occlusion `ao` and the cavity
// (never the direct light, D39, D40); and the night floor (`night_radiance`, D41). The sky
// irradiance and the ground the bounce sees add the moon's share by `second_light_weight` (D43,
// additive), as the sky view and SH do, so moon shadowed ground is filled by the moonlit sky; at
// weight 0 the terms are skipped and the result is the sun's alone, bit for bit.
fn surface_radiance(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>, m: SurfaceMaterial, vis: f32, ao: f32, sky: SkyFrame) -> vec3<f32> {
    let r = max(length(p), bottom_radius() + ground_offset());
    let up = normalize(p);
    let sun = frame.sun_direction.xyz;
    let mu_sun = dot(up, sun);
    let e_sun = frame.sun_illuminance.rgb;
    let sun_transmittance = transmittance_to_top(r, mu_sun) * planet_shadow(r, mu_sun);
    var radiance = reflect_light(n, v, sun, m, e_sun * sun_transmittance * (max(dot(n, sun), 0.0) * vis));
    var e_horizontal = sky_irradiance(r, mu_sun) * e_sun * frame.params.z;
    // The moon's light, at most `frame.moon_light` or the second light's illuminance before its
    // transmittance, counts only against the sun's: where the sun's direct and sky light exceed it by more than `MOON_NEGLIGIBLE`
    // the moon's lookups are skipped (a full moon is about 1e-6 of the sun).
    let sun_light = max(max(e_horizontal.r, max(e_horizontal.g, e_horizontal.b)), max(e_sun.r, max(e_sun.g, e_sun.b)) * max(sun_transmittance.r, max(sun_transmittance.g, sun_transmittance.b)));
    let second_e = atmosphere_frame.second_illuminance.rgb * second_light_weight();
    let moon_lights = max(frame.moon_light.rgb, second_e);
    let moon_max = max(moon_lights.r, max(moon_lights.g, moon_lights.b));
    let moon_counts = moon_max > MOON_NEGLIGIBLE * sun_light;
    if frame.moon.w > 0.0 && moon_counts {
        let e_moon = moon_light(p, n);
        if any(e_moon > vec3<f32>(0.0)) {
            radiance += reflect_light(n, v, normalize(frame.moon.xyz), m, e_moon * vis);
        }
    }
    var ground_irradiance = e_sun * sun_transmittance * max(mu_sun, 0.0);
    let blend = second_light_weight();
    if blend > 0.0 && moon_counts {
        let second = atmosphere_frame.second_light.xyz;
        e_horizontal += sky_irradiance(r, dot(up, second)) * atmosphere_frame.second_illuminance.rgb * blend * frame.params.z;
        ground_irradiance += moon_light(p, up) * blend;
    }
    let hemisphere = 0.5 + 0.5 * dot(n, up);
    ground_irradiance = e_horizontal + ground_irradiance;
    let bounce = atmosphere.ground.rgb * ground_irradiance * (1.0 - hemisphere);
    let occlusion = ao * (1.0 - m.cavity);
    // Reflected rays under the horizon are lifted onto it.
    var reflected = reflect(-v, n);
    let rise = dot(reflected, up);
    if rise < 0.01 {
        reflected = normalize(reflected + up * (0.01 - rise));
    }
    var shapes = sky_shapes(n, reflected, up, sky);
    // Under the fog its even light stands in for the sky (D60).
    let veil = fog_veil(p);
    let e_sky = mix(e_horizontal, fog_irradiance(), veil);
    shapes.n = mix(shapes.n, vec3<f32>(0.5 + 0.5 * dot(n, up)), veil);
    shapes.r = mix(shapes.r, vec3<f32>(0.5 + 0.5 * dot(reflected, up)), veil);
    radiance += m.albedo / PI * (e_sky * shapes.n + bounce) * occlusion;

    // The sky the GGX lobe reflects: the mean sky radiance over the hemisphere around the
    // reflected ray (its irradiance over pi), sharpening to the sky view LUTs of both lights
    // along the ray for smooth surfaces seen from a low camera.
    if m.glossy {
        let n_v = max(dot(n, v), 1.0e-4);
        var env = e_sky * shapes.r / PI;
        let sharp = sky.sharp * (1.0 - veil) * (1.0 - smoothstep(SHARP_REFLECTION_BELOW, MEAN_REFLECTION_ABOVE, m.roughness));
        if sharp > 0.0 {
            let lut = sky_view_lights(sky_view_lut, sky.lut_camera, rotate_onto(reflected, up, sky.up), false) * frame.params.z;
            env = mix(env, lut, sharp);
        }
        radiance += env * (env_brdf(F0_DIELECTRIC, m.roughness, n_v) * specular_occlusion(n_v, occlusion, m.roughness));
    }

    return radiance + m.albedo * atmosphere_frame.night_radiance.rgb * hemisphere * m.night;
}

// The terms of `surface_radiance` that vary slowly over the screen, split out for the half
// resolution lighting (`fs_ambient`). `surface_direct` is the sun's and the moon's light through
// the BRDF at full resolution. `ambient_terms` is the sky ambient, the ground bounce and the
// specular sky ambient: `diffuse` is `e_horizontal * shape + bounce` under the ambient occlusion
// `ao`, still to be multiplied by `albedo / pi * (1 - cavity)`; `specular` is the sky the GGX lobe
// reflects with its environment BRDF and specular occlusion (cavity included), for a glossy
// surface. The sum `surface_direct + albedo / pi * (1 - cavity) * diffuse + specular + albedo *
// night_radiance * hemisphere` is `surface_radiance`'s result, which the render comparison test in
// `crates/vx_render/src/lighting.rs` bounds; the expressions repeat its own, in its order.
fn surface_direct(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>, m: SurfaceMaterial, vis: f32) -> vec3<f32> {
    let r = max(length(p), bottom_radius() + ground_offset());
    let up = normalize(p);
    let sun = frame.sun_direction.xyz;
    let mu_sun = dot(up, sun);
    let e_sun = frame.sun_illuminance.rgb;
    let sun_transmittance = transmittance_to_top(r, mu_sun) * planet_shadow(r, mu_sun);
    var radiance = reflect_light(n, v, sun, m, e_sun * sun_transmittance * (max(dot(n, sun), 0.0) * vis));
    if frame.moon.w > 0.0 {
        let e_horizontal = sky_irradiance(r, mu_sun) * e_sun * frame.params.z;
        let sun_light = max(max(e_horizontal.r, max(e_horizontal.g, e_horizontal.b)), max(e_sun.r, max(e_sun.g, e_sun.b)) * max(sun_transmittance.r, max(sun_transmittance.g, sun_transmittance.b)));
        let second_e = atmosphere_frame.second_illuminance.rgb * second_light_weight();
        let moon_lights = max(frame.moon_light.rgb, second_e);
        let moon_max = max(moon_lights.r, max(moon_lights.g, moon_lights.b));
        if moon_max > MOON_NEGLIGIBLE * sun_light {
            let e_moon = moon_light(p, n);
            if any(e_moon > vec3<f32>(0.0)) {
                radiance += reflect_light(n, v, normalize(frame.moon.xyz), m, e_moon * vis);
            }
        }
    }
    return radiance;
}

struct AmbientTerms {
    diffuse: vec3<f32>,
    specular: vec3<f32>,
};

fn ambient_terms(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>, roughness: f32, cavity: f32, ao: f32, sky: SkyFrame) -> AmbientTerms {
    let r = max(length(p), bottom_radius() + ground_offset());
    let up = normalize(p);
    let sun = frame.sun_direction.xyz;
    let mu_sun = dot(up, sun);
    let e_sun = frame.sun_illuminance.rgb;
    let sun_transmittance = transmittance_to_top(r, mu_sun) * planet_shadow(r, mu_sun);
    var e_horizontal = sky_irradiance(r, mu_sun) * e_sun * frame.params.z;
    let sun_light = max(max(e_horizontal.r, max(e_horizontal.g, e_horizontal.b)), max(e_sun.r, max(e_sun.g, e_sun.b)) * max(sun_transmittance.r, max(sun_transmittance.g, sun_transmittance.b)));
    let second_e = atmosphere_frame.second_illuminance.rgb * second_light_weight();
    let moon_lights = max(frame.moon_light.rgb, second_e);
    let moon_max = max(moon_lights.r, max(moon_lights.g, moon_lights.b));
    let moon_counts = moon_max > MOON_NEGLIGIBLE * sun_light;
    var ground_irradiance = e_sun * sun_transmittance * max(mu_sun, 0.0);
    let blend = second_light_weight();
    if blend > 0.0 && moon_counts {
        let second = atmosphere_frame.second_light.xyz;
        e_horizontal += sky_irradiance(r, dot(up, second)) * atmosphere_frame.second_illuminance.rgb * blend * frame.params.z;
        ground_irradiance += moon_light(p, up) * blend;
    }
    let hemisphere = 0.5 + 0.5 * dot(n, up);
    ground_irradiance = e_horizontal + ground_irradiance;
    let bounce = atmosphere.ground.rgb * ground_irradiance * (1.0 - hemisphere);
    var reflected = reflect(-v, n);
    let rise = dot(reflected, up);
    if rise < 0.01 {
        reflected = normalize(reflected + up * (0.01 - rise));
    }
    var shapes = sky_shapes(n, reflected, up, sky);
    // Under the fog its even light stands in for the sky (D60).
    let veil = fog_veil(p);
    let e_sky = mix(e_horizontal, fog_irradiance(), veil);
    shapes.n = mix(shapes.n, vec3<f32>(0.5 + 0.5 * dot(n, up)), veil);
    shapes.r = mix(shapes.r, vec3<f32>(0.5 + 0.5 * dot(reflected, up)), veil);
    var out: AmbientTerms;
    out.diffuse = (e_sky * shapes.n + bounce) * ao;

    let occlusion = ao * (1.0 - cavity);
    let n_v = max(dot(n, v), 1.0e-4);
    var env = e_sky * shapes.r / PI;
    let sharp = sky.sharp * (1.0 - veil) * (1.0 - smoothstep(SHARP_REFLECTION_BELOW, MEAN_REFLECTION_ABOVE, roughness));
    if sharp > 0.0 {
        let lut = sky_view_lights(sky_view_lut, sky.lut_camera, rotate_onto(reflected, up, sky.up), false) * frame.params.z;
        env = mix(env, lut, sharp);
    }
    out.specular = env * (env_brdf(F0_DIELECTRIC, roughness, n_v) * specular_occlusion(n_v, occlusion, roughness));
    return out;
}

// How wet the terrain is at `h_ground` above the mean radius (D39): in a band up to `band` metres
// (`WET_BAND_M` by the sea and the lakes, `RIVER_WET_BAND_M` on a river bank) above the local
// water level `ground.x` (`water_at` at the terrain's direction or the river's level, NO_LEVEL
// without water there or where the terrain lies under a water surface). Submerged terrain keeps
// its dry albedo, so the shallows stay turquoise over pale sand; the foam covers the water line.
fn wetness(h_ground: f32, ground: vec2<f32>, band: f32) -> f32 {
    if ground.x <= NO_WATER_BELOW {
        return 0.0;
    }
    let above = h_ground - ground.x;
    if above < 0.0 {
        // Under the level: water drawn over it, or a dry hollow beyond the depth allowance.
        return 0.0;
    }
    return 1.0 - smoothstep(0.5 * band, band, above);
}

// Radiance of the sun disc along `dir` above the atmosphere, limb darkened, normalised so the
// disc integrates to the sun's illuminance. `sin_angle` is the sine of the angle to the centre
// and `aa` its screen space derivative.
fn sun_disc(sin_angle: f32, aa: f32, facing: bool) -> vec3<f32> {
    let radius = frame.sun_direction.w;
    if !facing || radius <= 0.0 {
        return vec3<f32>(0.0);
    }
    let edge = clamp((radius - sin_angle) / max(aa, 1.0e-6) + 0.5, 0.0, 1.0);
    if edge <= 0.0 {
        return vec3<f32>(0.0);
    }
    let x = min(sin_angle / radius, 1.0);
    let mu_limb = sqrt(max(1.0 - x * x, 0.0));
    let limb = 1.0 - LIMB_DARKENING * (1.0 - mu_limb);
    let centre = 1.0 / (PI * radius * radius * (1.0 - LIMB_DARKENING / 3.0));
    return frame.sun_illuminance.rgb * centre * limb * edge;
}

// From outside the atmosphere the per pixel march serves a small planet disc (a sharp limb, few
// pixels) and the LUTs a large one, crossfaded between these angular radii of the atmosphere.
const MARCH_BELOW_RAD: f32 = 0.1047;
const LUTS_ABOVE_RAD: f32 = 0.1745;

struct AirPath {
    transmittance: vec3<f32>,
    // In-scattered radiance, sun illuminance included.
    luminance: vec3<f32>,
};

// The atmosphere between the camera and the point `distance` along unit `dir` through pixel
// `uv`: the froxel volume blended with the per pixel march as described at the top of the file.
// `camera` is the camera lifted above the view ground, `camera_up` its unit up, `inside` whether
// it is inside the atmosphere, `lut_weight` the share of the LUTs from outside it and
// `atmosphere_radius_rad` the atmosphere's angular radius seen from it. The froxels and the
// march's share come from `aerial_froxel` in atmosphere.wgsl, which places the band at the
// silhouette itself (D44), so the last three are not read here.
fn air_path(
    uv: vec2<f32>,
    dir: vec3<f32>,
    distance: f32,
    camera: vec3<f32>,
    camera_up: vec3<f32>,
    inside: bool,
    lut_weight: f32,
    atmosphere_radius_rad: f32,
) -> AirPath {
    // The froxels' radiance carries the lights' illuminance; their transmittance is per channel.
    let aerial = aerial_froxel(aerial_lut, uv, dir, distance, lut_weight);
    var air = air_with_march(aerial, dir, distance, camera);
    // The fog of the valleys lies in front of all of it (D60); a camera under water has none.
    let fog = select(fog_depth(dir, distance), 0.0, camera_under_water());
    if fog > 0.0 {
        let clear = exp(-fog);
        air.luminance = mix(fog_radiance(dir), air.luminance, clear);
        air.transmittance *= clear;
    }
    return air;
}

// Whether the camera is under the ocean's, a lake's or a river's level, which comes from the CPU
// (`level_at` in water.rs), decided in f64.
fn camera_under_water() -> bool {
    return water.view.z > 0.5 && water.air.z > NO_WATER_BELOW && water.camera.w < water.air.z;
}

// The froxels' `aerial` composed with the per pixel march by its `march_weight`: the march
// towards the sun plus the march towards the second light times `second_light_weight`, as the
// froxels add them (D43, `march_view_lights`), the transmittance the medium's alone. With the
// weight at 0 the second march is skipped and the result is the sun's march as before the pair,
// bit for bit.
fn air_with_march(aerial: AerialFroxel, dir: vec3<f32>, distance: f32, camera: vec3<f32>) -> AirPath {
    let march_weight = aerial.march_weight;
    var out: AirPath;
    out.transmittance = aerial.transmittance;
    out.luminance = aerial.value.rgb;
    if march_weight > 0.0 {
        let march = march_view_lights(camera, dir, distance);
        out.transmittance = mix(out.transmittance, march.transmittance, march_weight);
        out.luminance = mix(out.luminance, march.luminance, march_weight);
    }
    return out;
}

// What the aerial perspective and the terrain terms need of the camera, the same for every
// pixel (the lines `fs_main` computes inline).
struct CameraSetup {
    camera_raw: vec3<f32>,
    camera: vec3<f32>,
    lut_camera: vec3<f32>,
    camera_up: vec3<f32>,
    inside: bool,
    lut_weight: f32,
    atmosphere_radius_rad: f32,
};

fn camera_setup() -> CameraSetup {
    var out: CameraSetup;
    out.camera_raw = frame.camera.xyz;
    out.camera = lift_above_view_ground(out.camera_raw);
    out.lut_camera = lift_above_ground(out.camera_raw);
    let camera_r = length(out.camera);
    out.camera_up = out.camera / camera_r;
    out.inside = camera_r < top_radius();
    out.lut_weight = 1.0;
    out.atmosphere_radius_rad = PI;
    if !out.inside {
        out.atmosphere_radius_rad = asin(min(top_radius() / camera_r, 1.0));
        out.lut_weight = smoothstep(MARCH_BELOW_RAD, LUTS_ABOVE_RAD, out.atmosphere_radius_rad);
    }
    return out;
}

// The slowly varying terms of one terrain pixel: the ambient terms and the air in front of it.
struct LowFrequency {
    ambient: AmbientTerms,
    air: AirPath,
};

fn low_frequency(
    uv: vec2<f32>,
    pos: vec3<f32>,
    distance: f32,
    dir: vec3<f32>,
    normal: vec3<f32>,
    roughness: f32,
    cavity: f32,
    ao: f32,
    sky: SkyFrame,
    cam: CameraSetup,
) -> LowFrequency {
    var out: LowFrequency;
    out.ambient = ambient_terms(cam.camera_raw + pos, normal, -dir, roughness, cavity, ao, sky);
    out.air = air_path(uv, dir, distance, cam.camera, cam.camera_up, cam.inside, cam.lut_weight, cam.atmosphere_radius_rad);
    return out;
}

struct AmbientOut {
    @location(0) layer0: vec4<f32>,
    @location(1) layer1: vec4<f32>,
    @location(2) layer2: vec4<f32>,
};

// The half resolution diffuse ambient is stored divided by the hemisphere weight `0.5 + 0.5 n.up`
// of its texel's normal and multiplied by that of the pixel's own normal, so the pixel scale
// relief of the normals (the detail normal of D49) survives the upsample; the weight is floored
// so a normal facing down never divides by a value near zero.
const RELIEF_FLOOR: f32 = 0.2;

fn relief_weight(n: vec3<f32>, p: vec3<f32>) -> f32 {
    return max(0.5 + 0.5 * dot(n, normalize(p)), RELIEF_FLOOR);
}

// Largest distance the f16 distance channel holds.
const AMBIENT_MAX_DISTANCE_M: f32 = 60000.0;

// Half resolution pass: the low frequency terms of the pixel at the top left of each 2 x 2 quad
// into `ambient_tex`'s three layers. Sky pixels and the ground fallback write distance 0, which the
// upsample treats as no data; those pixels are shaded at full resolution.
@fragment
fn fs_ambient(in: VertexOut) -> AmbientOut {
    var out: AmbientOut;
    out.layer0 = vec4<f32>(0.0);
    out.layer1 = vec4<f32>(0.0);
    out.layer2 = vec4<f32>(0.0);
    let texel = vec2<i32>(in.clip.xy);
    let coord = min(texel * 2, vec2<i32>(frame.params.xy) - 1);
    let depth = textureLoad(depth_tex, coord, 0);
    if depth == 0.0 {
        return out;
    }
    let uv = (vec2<f32>(coord) + 0.5) / frame.params.xy;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let pos = unproject(ndc, depth);
    let distance = length(pos);
    let dir = pos / max(distance, 1.0e-6);
    let cam = camera_setup();
    let sky = sky_frame(cam.lut_camera);
    let albedo = textureLoad(albedo_tex, coord, 0);
    let packed = textureLoad(normal_tex, coord, 0);
    let normal = surface_normal(packed.xyz, cam.camera_raw + pos);
    let ao_last = vec2<i32>(textureDimensions(ao_tex)) - 1;
    let ao = textureLoad(ao_tex, min(texel, ao_last), 0).x;
    let low = low_frequency(uv, pos, distance, dir, normal, albedo.a, side_of(packed.w).cavity, ao, sky, cam);
    let pre = exposure.pre;
    out.layer0 = vec4<f32>(low.ambient.diffuse / relief_weight(normal, cam.camera_raw + pos) * pre, min(distance, AMBIENT_MAX_DISTANCE_M));
    // Inside the atmosphere the froxels' transmittance is grey; the mean stands for it.
    let transmittance = dot(low.air.transmittance, vec3<f32>(1.0 / 3.0));
    out.layer1 = vec4<f32>(low.ambient.specular * pre, transmittance);
    out.layer2 = vec4<f32>(low.air.luminance * pre, through_clouds(pos));
    return out;
}

// Relative distance difference under which all four taps of the quad blend by the hardware
// bilinear filter; beyond it the taps are weighed by a Gaussian of the difference (sigma
// `UPSAMPLE_SIGMA`), and a pixel whose best tap weighs under `UPSAMPLE_MIN_MATCH` has no match
// and takes the tap closest in distance. (An inline full resolution fallback for such pixels
// measured 0.5 ms slower in total: its code kept the whole pass at its register count.)
const UPSAMPLE_CONSISTENT: f32 = 0.15;
const UPSAMPLE_SIGMA: f32 = 0.1;
const UPSAMPLE_MIN_MATCH: f32 = 0.3;

struct Upsampled {
    diffuse: vec3<f32>,
    specular: vec3<f32>,
    luminance: vec3<f32>,
    transmittance: vec3<f32>,
    // Share of the shadow light that passes the clouds.
    clouds: f32,
    // Whether any texel holds terrain; without one the caller computes the air itself.
    found: bool,
};

// The low frequency terms at full resolution pixel `coord`, `distance` metres from the camera,
// from the half resolution layers, in the units of `low_frequency` (the pre-exposure divided out).
// Uses only `textureLoad` and `textureSampleLevel`, valid in non uniform control flow.
fn upsample_low_frequency(coord: vec2<i32>, distance: f32) -> Upsampled {
    var out: Upsampled;
    out.diffuse = vec3<f32>(0.0);
    out.specular = vec3<f32>(0.0);
    out.luminance = vec3<f32>(0.0);
    out.transmittance = vec3<f32>(1.0);
    out.clouds = 1.0 - atmosphere_frame.cloud_wind.w;
    out.found = true;
    let size = vec2<i32>(textureDimensions(ambient_tex));
    let last = size - 1;
    let base = min(coord >> vec2<u32>(1u), last);
    let far = min(base + 1, last);
    let t00 = textureLoad(ambient_tex, base, 0, 0);
    let t10 = textureLoad(ambient_tex, vec2<i32>(far.x, base.y), 0, 0);
    let t01 = textureLoad(ambient_tex, vec2<i32>(base.x, far.y), 0, 0);
    let t11 = textureLoad(ambient_tex, far, 0, 0);
    let f = vec2<f32>(coord & vec2<i32>(1)) * 0.5;
    let g = 1.0 - f;
    let w = vec4<f32>(g.x * g.y, f.x * g.y, g.x * f.y, f.x * f.y);
    let used = w > vec4<f32>(0.0);
    let error = (vec4<f32>(t00.a, t10.a, t01.a, t11.a) - distance) / distance;
    let inv_pre = 1.0 / max(exposure.pre, 1.0e-30);
    if all((abs(error) <= vec4<f32>(UPSAMPLE_CONSISTENT)) | !used) {
        let uv = (vec2<f32>(coord) * 0.5 + 0.5) / vec2<f32>(size);
        out.diffuse = (t00.rgb * w.x + t10.rgb * w.y + t01.rgb * w.z + t11.rgb * w.w) * inv_pre;
        out.specular = textureSampleLevel(ambient_tex, lut_sampler, uv, 1, 0.0).rgb * inv_pre;
        let air = textureSampleLevel(ambient_tex, lut_sampler, uv, 2, 0.0);
        out.luminance = air.rgb * inv_pre;
        out.clouds = air.a;
        out.transmittance = vec3<f32>(textureSampleLevel(ambient_tex, lut_sampler, uv, 1, 0.0).a);
        return out;
    }
    let scaled = error / UPSAMPLE_SIGMA;
    let gauss = exp(-scaled * scaled);
    let best = max(max(select(0.0, gauss.x, used.x), select(0.0, gauss.y, used.y)), max(select(0.0, gauss.z, used.z), select(0.0, gauss.w, used.w)));
    var k: vec4<f32>;
    if best < UPSAMPLE_MIN_MATCH {
        // No tap matches (a thin feature, or only sky taps): the tap closest in distance.
        // Sky taps hold no terms, so a pixel among them alone is not found.
        let found = used & (vec4<f32>(t00.a, t10.a, t01.a, t11.a) > vec4<f32>(0.0));
        if !any(found) {
            out.found = false;
            // The horizontal sky irradiance stands for the ambient of so thin a feature.
            out.diffuse = vec3<f32>(sky_sh.coefficients[0].w, sky_sh.coefficients[1].w, sky_sh.coefficients[2].w);
            return out;
        }
        let miss = select(vec4<f32>(1.0e30), abs(error), found);
        let nearest = min(min(miss.x, miss.y), min(miss.z, miss.w));
        k = select(vec4<f32>(0.0), vec4<f32>(1.0), miss == vec4<f32>(nearest));
        k = k / (k.x + k.y + k.z + k.w);
    } else {
        let ws = w * gauss;
        k = ws / (ws.x + ws.y + ws.z + ws.w);
    }
    out.diffuse = (t00.rgb * k.x + t10.rgb * k.y + t01.rgb * k.z + t11.rgb * k.w) * inv_pre;
    let p10 = vec2<i32>(far.x, base.y);
    let p01 = vec2<i32>(base.x, far.y);
    out.specular = (textureLoad(ambient_tex, base, 1, 0).rgb * k.x + textureLoad(ambient_tex, p10, 1, 0).rgb * k.y + textureLoad(ambient_tex, p01, 1, 0).rgb * k.z + textureLoad(ambient_tex, far, 1, 0).rgb * k.w) * inv_pre;
    let air = textureLoad(ambient_tex, base, 2, 0) * k.x + textureLoad(ambient_tex, p10, 2, 0) * k.y + textureLoad(ambient_tex, p01, 2, 0) * k.z + textureLoad(ambient_tex, far, 2, 0) * k.w;
    out.luminance = air.rgb * inv_pre;
    out.clouds = air.a;
    out.transmittance = vec3<f32>(textureLoad(ambient_tex, base, 1, 0).a * k.x + textureLoad(ambient_tex, p10, 1, 0).a * k.y + textureLoad(ambient_tex, p01, 1, 0).a * k.z + textureLoad(ambient_tex, far, 1, 0).a * k.w);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(in.clip.xy);
    let uv = in.clip.xy / frame.params.xy;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let ray = normalize(unproject(ndc, 1.0));
    let sun = frame.sun_direction.xyz;
    // Derivatives need uniform control flow, so the sun's angular distance and the pixel's
    // angular size are taken here.
    let sin_sun = length(cross(ray, sun));
    let sun_aa = fwidth(sin_sun);
    let pixel_rad = length(fwidth(ray));

    let depth = textureLoad(depth_tex, coord, 0);
    let e_sun = frame.sun_illuminance.rgb;
    let camera_raw = frame.camera.xyz;
    // View rays start from the camera lifted only above the view ground (valleys below the mean
    // radius keep their haze); the LUT lookups use the camera lifted to the mean radius.
    let camera = lift_above_view_ground(camera_raw);
    let lut_camera = lift_above_ground(camera_raw);
    let camera_r = length(camera);
    let camera_up = camera / camera_r;
    let inside = camera_r < top_radius();
    var lut_weight = 1.0;
    var atmosphere_radius_rad = PI;
    if !inside {
        atmosphere_radius_rad = asin(min(top_radius() / camera_r, 1.0));
        lut_weight = smoothstep(MARCH_BELOW_RAD, LUTS_ABOVE_RAD, atmosphere_radius_rad);
    }

    // A surface is terrain, or the ground sphere where a ray meets it with no terrain drawn (a
    // streaming hole), lit with the ground albedo. The sphere sits at the radius the terrain never
    // dips below, so it never shows through valleys under the mean radius.
    var surface = false;
    var fallback = false;
    var distance = 0.0;
    var dir = ray;
    var pos = vec3<f32>(0.0);
    if depth == 0.0 {
        let fallback_radius = view_ground_radius();
        let t_ground = ray_sphere_nearest(camera, ray, fallback_radius);
        // From inside the sphere (a camera flown under the terrain) every ray would exit through
        // it, so the fallback applies only from outside.
        if t_ground >= 0.0 && length(camera_raw) > fallback_radius {
            surface = true;
            fallback = true;
            distance = t_ground;
        }
    } else {
        pos = unproject(ndc, depth);
        surface = true;
        distance = length(pos);
        dir = pos / max(distance, 1.0e-6);
    }

    // The water (D33, D42): where the pixel lies under it, and whether the camera does. Every
    // term is skipped with the water off (`water.view.z`, `--no-water`), which measures its share,
    // and for a face inside the ship the camera is in, whose rooms stay dry below the level.
    var indoors = false;
    var sight: RoomSight;
    sight.aboard = 0.0;
    sight.entry = FAR;
    if SHIPS && depth > 0.0 {
        indoors = side_of(textureLoad(normal_tex, coord, 0).w).inside;
        if indoors {
            sight = room_sight(pos, dir, distance);
        }
    }
    // All water in front of an inside face fades with the camera's way in, as the air does.
    let dry = water.view.z <= 0.5 || sight.aboard >= 1.0;
    var hit = no_water();
    var under = false;
    var b = 0.0;
    var t_ground = FAR;
    var h_ground = 0.0;
    if !dry {
        b = dot(camera_raw, ray);
        // Distance along the ray of a reverse-Z depth (vx_core::Projection: depth = near / view z).
        let depth_scale = water.forward.w / dot(water.forward.xyz, ray);
        if depth > 0.0 {
            t_ground = depth_scale / depth;
            h_ground = altitude_along(t_ground, b);
        }
        // The level over the camera comes from the CPU (`level_at` in water.rs), decided in f64.
        under = water.air.z > NO_WATER_BELOW && water.camera.w < water.air.z;
        if !under {
            hit = find_water(coord, ray, depth, depth_scale, b, t_ground, h_ground, WET_BAND_M);
            // A level that meets the ray in a room is not there.
            if indoors && hit.t >= sight.entry {
                hit = no_water();
            }
        }
        if indoors {
            t_ground = min(t_ground, sight.entry);
        }
    }
    let wet = hit.t < FAR;
    var shade: WaterShade;
    shade.surface = vec3<f32>(0.0);
    shade.through = vec3<f32>(1.0);
    if wet {
        let at = hit.t * ray;
        water_visibility = sun_visibility_under_clouds(at, normalize(camera_raw + at), hit.t) * through_clouds(at);
        shade = shade_water(coord, ray, hit, t_ground, h_ground);
        if SHIPS {
            shade.surface *= 1.0 - sight.aboard;
            shade.through = mix(shade.through, vec3<f32>(1.0), sight.aboard);
        }
        if hit.river && all(coord % vec2<i32>(COVERAGE_STRIDE) == vec2<i32>(0)) {
            atomicAdd(&river_coverage, 1u);
        }
    }
    // The half resolution lighting's air in front of the terrain (SPLIT_LIGHTING), where found.
    var split_air: AirPath;
    split_air.transmittance = vec3<f32>(1.0);
    split_air.luminance = vec3<f32>(0.0);
    var have_air = false;
    // The surface's own radiance, skipped where the water hides it.
    var colour = vec3<f32>(0.0);
    if surface && max(shade.through.r, max(shade.through.g, shade.through.b)) > THROUGH_MIN {
        let sky = sky_frame(lut_camera);
        if fallback {
            let p = camera + distance * ray;
            var ground: SurfaceMaterial;
            ground.albedo = atmosphere.ground.rgb;
            ground.roughness = 1.0;
            ground.cavity = 0.0;
            ground.glossy = false;
            ground.night = 1.0;
            colour = surface_radiance(p, normalize(p), -ray, ground, 1.0, 1.0, sky);
        } else {
            let albedo = textureLoad(albedo_tex, coord, 0);
            let packed = textureLoad(normal_tex, coord, 0);
            let normal = surface_normal(packed.xyz, camera_raw + pos);
            var m: SurfaceMaterial;
            m.albedo = albedo.rgb;
            m.roughness = albedo.a;
            let side = side_of(packed.w);
            m.cavity = side.cavity;
            m.night = select(1.0, 1.0 - side.cavity, side.inside);
            // Under a river the bed is wet ground (continuous with the wet bank where the surface
            // thins out at the shore) and keeps its gloss, which the water's transmission scales.
            m.glossy = sight.aboard > 0.0 || (!under && (!wet || hit.river));
            if !dry && !indoors {
                let w = select(wetness(h_ground, hit.ground, wet_band_of(hit)), 1.0, hit.river) * water_fade(hit);
                m.albedo *= mix(1.0, WET_ALBEDO, w);
                m.roughness = mix(m.roughness, WET_ROUGHNESS, w);
            }
            // Before the upsample, whose results would stay in registers across the shadow lookups.
            var sun_vis = sun_visibility_under_clouds(pos, normal, distance);
            if SPLIT_LIGHTING {
                let p = camera_raw + pos;
                let up = upsample_low_frequency(coord, distance);
                sun_vis *= up.clouds;
                let diffuse = up.diffuse * relief_weight(normal, p);
                let specular = up.specular;
                split_air.luminance = up.luminance;
                split_air.transmittance = up.transmittance;
                have_air = up.found;
                let hemisphere = 0.5 + 0.5 * dot(normal, normalize(p));
                colour = surface_direct(p, normal, -dir, m, sun_vis)
                    + m.albedo / PI * (1.0 - m.cavity) * diffuse
                    + select(vec3<f32>(0.0), specular, m.glossy)
                    + m.albedo * atmosphere_frame.night_radiance.rgb * hemisphere * m.night;
            } else {
                sun_vis *= through_clouds(pos);
                let ao = ao_at(coord, distance, normal);
                colour = surface_radiance(camera_raw + pos, normal, -dir, m, sun_vis, ao, sky);
            }
        }
    }

    var out = vec3<f32>(0.0);
    // Share of the surface's light that reaches the camera, for the light the ships add to it.
    var through = vec3<f32>(1.0);
    if surface || wet {
        // The atmosphere in front of the water surface or the terrain, applied once.
        var air: AirPath;
        if wet {
            air = air_path(uv, ray, hit.t, camera, camera_up, inside, lut_weight, atmosphere_radius_rad);
        } else if SPLIT_LIGHTING && have_air && inside {
            air = split_air;
        } else {
            air = air_path(uv, dir, distance, camera, camera_up, inside, lut_weight, atmosphere_radius_rad);
        }
        if indoors {
            // The sun and the sky do not light the air of the rooms the camera is in.
            air.luminance *= 1.0 - sight.aboard;
            air.transmittance = mix(air.transmittance, vec3<f32>(1.0), sight.aboard);
        }
        if SHIPS {
            through = shade.through * air.transmittance;
        }
        out = (shade.surface + shade.through * colour) * air.transmittance + air.luminance;
    } else {
        out = sky_radiance(ray, sun, sin_sun, sun_aa, pixel_rad, camera, lut_camera, lut_weight);
        if !under {
            out = through_fog(out, ray, FOG_SKY_M);
        }
    }
    if under {
        let seen = under_water(out, ray, b, t_ground, water.air.z);
        if SHIPS {
            out = mix(seen.radiance, out, sight.aboard);
            through *= mix(seen.through, vec3<f32>(1.0), sight.aboard);
        } else {
            out = seen.radiance;
        }
    }
    // One factor blends all three channels of the ships' light, so it is the mean: the lamps keep
    // their colour in the water, and lose the right amount of light in sum for white ones.
    let share = select(1.0, dot(through, vec3<f32>(1.0 / 3.0)), SHIPS);
    return vec4<f32>(min(out * exposure.pre, vec3<f32>(HDR_MAX)), share);
}

// Half resolution pass: the cloud layer behind the pixel at the top left of each 2 x 2 quad, with
// the air and the fog between it and the camera (D60): radiance times opacity, times
// `exposure.pre`, and the opacity. The clouds are soft enough for it; what hides them is not, so
// `fs_clouds` decides that per pixel, and texels hidden for every pixel that reads them stay empty.
@fragment
fn fs_clouds_half(in: VertexOut) -> @location(0) vec4<f32> {
    let last = vec2<i32>(frame.params.xy) - 1;
    let coord = min(vec2<i32>(in.clip.xy) * 2, last);
    let uv = (vec2<f32>(coord) + 0.5) / frame.params.xy;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let ray = normalize(unproject(ndc, 1.0));
    let pixel_rad = length(fwidth(ray));
    if camera_under_water() {
        return vec4<f32>(0.0);
    }
    let cam = camera_setup();
    // The farthest of the pixels that read this texel (reverse-Z).
    var depth = 1.0;
    for (var i = 0; i < 9; i++) {
        let at = clamp(coord + vec2<i32>(i % 3 - 1, i / 3 - 1), vec2<i32>(0), last);
        depth = min(depth, textureLoad(depth_tex, at, 0));
    }
    var end = FOG_SKY_M;
    if depth > 0.0 {
        end = length(unproject(ndc, depth));
    } else {
        // The ground fallback of `fs_main`.
        let t_ground = ray_sphere_nearest(cam.camera, ray, view_ground_radius());
        if t_ground >= 0.0 && length(cam.camera_raw) > view_ground_radius() {
            end = t_ground;
        }
    }
    if distance_to_clouds(ray) >= end {
        return vec4<f32>(0.0);
    }
    let cloud = cloud_layer(ray, end, pixel_rad);
    if cloud.opacity <= 0.0 {
        return vec4<f32>(0.0);
    }
    let air = air_path(uv, ray, cloud.distance, cam.camera, cam.camera_up, cam.inside, cam.lut_weight, cam.atmosphere_radius_rad);
    let seen = (cloud.radiance * air.transmittance + air.luminance) * exposure.pre;
    return vec4<f32>(min(seen, vec3<f32>(HDR_MAX)) * cloud.opacity, cloud.opacity);
}

// Blends `cloud_tex` over the lit image, less where the terrain pierces the layer, and the inside
// of a closed deck over both. Drawn only while there are clouds. A room keeps them out, so they
// fade on the inside faces of the ship the camera is in as the air does in `fs_main`.
@fragment
fn fs_clouds(in: VertexOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(in.clip.xy);
    let texel = (vec2<f32>(coord) * 0.5 + 0.5) / vec2<f32>(textureDimensions(cloud_tex));
    var out = textureSampleLevel(cloud_tex, lut_sampler, texel, 0.0);
    let depth = textureLoad(depth_tex, coord, 0);
    if out.a > 0.0 && depth > 0.0 {
        let uv = in.clip.xy / frame.params.xy;
        let pos = unproject(vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0), depth);
        let distance = length(pos);
        out *= clamp((distance - distance_to_clouds(pos / distance)) / CLOUD_CONTACT_M, 0.0, 1.0);
    }
    if !camera_under_water() {
        let around = inside_deck();
        out = out * (1.0 - around.a) + vec4<f32>(around.rgb * exposure.pre, 1.0) * around.a;
    }
    if SHIPS && out.a > 0.0 && depth > 0.0 && side_of(textureLoad(normal_tex, coord, 0).w).inside {
        let uv = in.clip.xy / frame.params.xy;
        let pos = unproject(vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0), depth);
        let distance = length(pos);
        out *= 1.0 - room_sight(pos, pos / distance, distance).aboard;
    }
    // Nothing to blend over most of the ground.
    if out.a <= 0.0 {
        discard;
    }
    return out;
}

// The air along unit `ray` with no surface in front: the in-scattering with the lights'
// illuminance applied and the transmittance to space.
struct SkyAir {
    luminance: vec3<f32>,
    transmittance: vec3<f32>,
};

// `SkyAir` along unit `ray`: the sky view LUT at `lut_camera` blended with the per pixel march
// from `camera` by `1 - lut_weight` (from outside the atmosphere a planet small on screen), the
// sun's plus the second light's LUT and march times `second_light_weight`, so the sky is moonlit
// where the moon is the dominant light and the sun still lights the air it reaches, such as the
// limb seen from orbit over the night side (D43, additive). With the weight at 0 the second
// light's lookups are skipped and the result is the sun's alone, bit for bit as before the pair.
fn sky_air(ray: vec3<f32>, camera: vec3<f32>, lut_camera: vec3<f32>, lut_weight: f32) -> SkyAir {
    let e_sun = frame.sun_illuminance.rgb;
    let entry_or_miss = distance_to_atmosphere(camera, ray);
    let march_weight = 1.0 - lut_weight;
    let lut_used = lut_weight > 0.0 && entry_or_miss >= 0.0;
    var lut_luminance = vec3<f32>(0.0);
    var lut_transmittance = vec3<f32>(1.0);
    if lut_used {
        lut_luminance = sky_view_radiance(lut_camera, ray, false);
        let origin = lut_camera + max(distance_to_atmosphere(lut_camera, ray), 0.0) * ray;
        let origin_r = length(origin);
        lut_transmittance = transmittance_to_top(origin_r, dot(ray, origin / origin_r));
    }
    let blend = second_light_weight();
    let second = atmosphere_frame.second_light.xyz;
    // Both lights share one march while the second counts (`march_view_pair`).
    var march: ScatteringResult;
    march.luminance = vec3<f32>(0.0);
    march.transmittance = vec3<f32>(1.0);
    var march_second = vec3<f32>(0.0);
    if march_weight > 0.0 {
        if blend > 0.0 {
            let pair = march_view_pair(camera, ray, 1.0e30, second);
            march.luminance = pair.sun;
            march.transmittance = pair.transmittance;
            march_second = pair.second;
        } else {
            march = march_view(camera, ray, 1.0e30);
        }
    }

    var out: SkyAir;
    out.luminance = mix(lut_luminance, march.luminance, march_weight) * e_sun;
    out.transmittance = mix(lut_transmittance, march.transmittance, march_weight);
    if blend > 0.0 {
        var lut_second = vec3<f32>(0.0);
        if lut_used {
            lut_second = sky_view_lookup(sky_view_lut_second, lut_camera, ray, second, false);
        }
        let second_sky = mix(lut_second, march_second, march_weight) * atmosphere_frame.second_illuminance.rgb;
        out.luminance += second_sky * blend;
    }
    return out;
}

// The sky along unit `ray` with no surface in front: the air's in-scattering (`sky_air`), the
// moon, the stars and the sun disc behind it, and the night floor.
fn sky_radiance(
    ray: vec3<f32>,
    sun: vec3<f32>,
    sin_sun: f32,
    sun_aa: f32,
    pixel_rad: f32,
    camera: vec3<f32>,
    lut_camera: vec3<f32>,
    lut_weight: f32,
) -> vec3<f32> {
    let air = sky_air(ray, camera, lut_camera, lut_weight);
    let sky = air.luminance;
    let view_transmittance = air.transmittance;
    var behind = vec3<f32>(0.0);
    var sun_visible = true;
    if frame.moon.w > 0.0 {
        let moon_centre = frame.moon.xyz;
        let t_moon = ray_sphere(-moon_centre, ray, frame.moon.w);
        if t_moon.x > 0.0 {
            let n = normalize(t_moon.x * ray - moon_centre);
            behind += moon_disc(n, ray, pixel_rad);
            sun_visible = false;
        }
    }
    // The moon hides the stars behind it as it hides the sun.
    if sun_visible {
        behind += star_radiance(ray, pixel_rad);
    }
    behind += sun_disc(sin_sun, sun_aa, sun_visible && dot(ray, sun) > 0.0);
    // The night floor glows from the air like airglow: full along a column as long as the
    // zenith column from the ground, none in space. A limb chord passes that length within
    // metres of the top, which left a hard ring around the planet seen from orbit, so the glow
    // also fades as the lowest altitude the ray reaches crosses the upper half of the atmosphere
    // (above any terrain at the defaults, so unchanged from the ground).
    let shell = ray_sphere(camera, ray, top_radius());
    let path = max(shell.y - max(shell.x, 0.0), 0.0);
    let depth_m = top_radius() - bottom_radius();
    let t_lowest = clamp(-dot(camera, ray), max(shell.x, 0.0), max(shell.y, 0.0));
    let lowest_m = length(camera + t_lowest * ray) - bottom_radius();
    let fade = 1.0 - smoothstep(0.5 * depth_m, depth_m, lowest_m);
    let glow = clamp(path / depth_m, 0.0, 1.0) * fade;
    behind *= 1.0 - deck_over(length(camera));
    return sky + view_transmittance * behind + atmosphere_frame.night_radiance.rgb * glow;
}
