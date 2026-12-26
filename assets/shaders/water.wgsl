// The water (D33, D42): the ocean and lakes as an analytic sphere cap per pixel from the water
// level map, rivers from the river depth target, and the view from under the water, shaded inside
// the lighting pass. Part of the lighting module, which is `atmosphere.wgsl`,
// `shadow_sample.wgsl`, `ao_sample.wgsl`, `night.wgsl`, this file and `lighting.wgsl` in that
// order (`crates/vx_render/src/lighting.rs`); it uses their structs, group 0 and group 2 bindings
// and lighting helpers, and `fs_main` in lighting.wgsl calls `find_water`, `shade_water` and
// `under_water`. Owns group 3 bindings 4 to 9, 12 and 14 of the lighting pass, and binding 13
// (the wave pattern's storage view) of the pattern pipeline. `Water` matches `WaterUniform` and
// `PaletteEntry` matches its namesake in `crates/vx_render/src/water.rs` (engineering rule 9).
//
// Per pixel: a water surface where the ray meets the sea level sphere before the terrain at a
// direction the map holds water, or where the terrain hit lies under the level of its own
// direction; a river corridor nearer than that surface replaces it (D52). The surface shows the
// terrain radiance behind it through the water (the bottom fading per channel, the water's own
// colour building up, with the absorption and scattering of its own body, D57), the sky and the
// sun glint by Fresnel on a wave normal that flattens with distance, and foam; the lighting
// applies the atmosphere in front of the surface once, so the bottom is attenuated before the
// aerial perspective (D42). The sea and the lakes foam where they are shallow, along the shore.
// A river's ripples run with its velocity (two phases of the advected pattern crossfaded, after
// Vlachos 2010), it foams only where it runs fast in a churning reach (cascades, riffles, falls),
// and its surface thins out over the first decimetres of depth and over the far fade, so the
// bed and the bank show through. No refraction offset of the bed: shading the terrain at another
// pixel puts the lighting over a register cliff, 0.1 to 0.2 ms on every pixel at 1080p even with
// no water on screen (M4.6 W, measured by hot reloading variants).
//
// Precision (D4, rule 1): every position is camera relative or relative to the planet centre
// through `frame.camera`. The camera's altitude comes from the CPU in f64 (`water.camera.w`);
// the altitudes of hits and the sphere roots are formed from it without the squares of
// planetary radii, so a camera a metre above the sea of a 600 km planet places the shoreline to
// millimetres rather than to the 6 cm of an f32 at that radius.
//
// Cost: the water's share of the lighting pass (`Budgets::WATER_MS`, measured as an A/B with
// `--no-water`) leaves a few hundred instructions per pixel on an M1 at 1080p. The hot path has
// no loops (naga bounds every loop on Metal, which costs more than a short body), distances come
// from linear depth, the level map is one gather, terms that depend only on the camera come from
// the CPU, and the wave normal is two texture samples.

struct Water {
    // x: time as a fraction of the time period. y: 1 when the level map is set and the water
    // drawn. z: cells per face of the level map, 0 without one. w: highest level on the map.
    params: vec4<f32>,
    // xyz: camera position relative to the planet centre (as `frame.camera`). w: camera altitude
    // above the mean radius in metres.
    camera: vec4<f32>,
    // x: angular size of a pixel. y: atmosphere height. z: 1 when the water is drawn this frame,
    // 0 skips every water term (`--no-water`, the A/B of D42). w: unused.
    view: vec4<f32>,
    // xyz: unit camera forward. w: near plane distance; a reverse-Z depth d at distance t along
    // unit ray r is near / (t dot(forward, r)).
    forward: vec4<f32>,
    // xyz: up at the camera the sky view LUT was computed for. w: zenith angle of its horizon.
    sky_up: vec4<f32>,
    // xyz: unit horizontal direction towards the sun there. w: 1 when the sun is off the zenith.
    sky_sun: vec4<f32>,
    // x: 1 when the camera is inside the atmosphere. y: angular radius of the atmosphere seen
    // from the camera (pi inside it). z: water level over the camera, NO_LEVEL without water
    // (decided on the CPU in f64). w: unused.
    air: vec4<f32>,
    // xyz: camera position modulo the wave period along each body fixed axis. w: 1 when river
    // corridors were drawn into the river targets this frame.
    wave_origin: vec4<f32>,
    // rgb: shallow absorption per metre of water path, how fast the bottom fades. w: unused.
    absorption_shallow: vec4<f32>,
    // rgb: deep absorption per metre of water path, how fast the water's own colour takes over.
    // w: unused.
    absorption_deep: vec4<f32>,
    // rgb: scattering colour, the albedo of deep water. w: Fresnel reflectance at normal
    // incidence.
    scattering: vec4<f32>,
    // rgb: foam albedo. w: foam depth, the water depth under which foam shows.
    foam: vec4<f32>,
    // x: wave amplitude (rms slope). y: wave scale (mean wavelength of the largest waves). z: far
    // field distance, where the waves have flattened out. w: sun glint exponent.
    waves: vec4<f32>,
    // Per wave layer, x: pattern periods per metre (a whole number of periods over the wave
    // period). y: slope amplitude. z: highest frequency of the layer, cycles per metre. w: unused.
    wave_layers: array<vec4<f32>, 2>,
    // Per wave layer, xyz: drift of the pattern in periods per time period (whole numbers, so
    // the pattern wraps with the time). w: unused.
    wave_drift: array<vec4<f32>, 2>,
    // rgb: the same three terms for clear river water, which a palette entry moves towards what
    // the water carries: shallow absorption, deep absorption and the albedo of deep water.
    // w: unused.
    river_absorption_shallow: vec4<f32>,
    river_absorption_deep: vec4<f32>,
    river_scattering: vec4<f32>,
    // rgb: the same three terms for clear lake water, which a palette entry moves in the same way.
    // w: unused.
    lake_absorption_shallow: vec4<f32>,
    lake_absorption_deep: vec4<f32>,
    lake_scattering: vec4<f32>,
    // xyz: unit east and north of the camera's tangent frame, the axes of the velocity in the
    // river attribute target. w: unused.
    camera_east: vec4<f32>,
    camera_north: vec4<f32>,
};

// One entry of the river look palette: a reach's look is the clear river look times `1 - w` of
// `absorption_shallow` plus the rgb terms (what the water carries, already weighted).
struct PaletteEntry {
    absorption_shallow: vec4<f32>,
    absorption_deep: vec4<f32>,
    scattering: vec4<f32>,
};

@group(3) @binding(4) var<uniform> water: Water;
@group(3) @binding(5) var river_depth_tex: texture_depth_2d;
@group(3) @binding(6) var level_map: texture_2d_array<f32>;
@group(3) @binding(7) var level_sampler: sampler;
@group(3) @binding(8) var wave_pattern: texture_3d<f32>;
@group(3) @binding(9) var wave_sampler: sampler;
// `RIVER_ATTRIBUTE_FORMAT` in river.rs: the velocity along `camera_east` and `camera_north` as
// two companded snorm8 over RIVER_SPEED_RANGE_M_S (bits 0 to 15), the palette index (16 to 23),
// the white water weight (24 to 27) and the fade (28 to 31: the far fade times the fade towards
// the corridor's outer edge), unorm4 each.
@group(3) @binding(12) var river_attr_tex: texture_2d<u32>;
@group(3) @binding(13) var wave_pattern_out: texture_storage_3d<rgba8snorm, write>;
@group(3) @binding(14) var<uniform> water_palette: array<PaletteEntry, 256>;
// Pixels on a grid of one in COVERAGE_STRIDE squared whose water is a river corridor, read
// back by `river_coverage.rs` (M4.8 W).
@group(3) @binding(15) var<storage, read_write> river_coverage: atomic<u32>;
const COVERAGE_STRIDE: i32 = 4;

// Levels under this are the map's no water sentinel (`PlanetAtlas::NO_WATER`, f32::MIN).
const NO_WATER_BELOW: f32 = -1.0e30;
const NO_LEVEL: f32 = -3.0e38;
const FAR: f32 = 1.0e30;
// Water path and depth behind a surface with nothing drawn behind it.
const DEEP_M: f32 = 1.0e5;
// Cosine of the critical angle of water (refractive index 1.33): flatter rays meet the surface
// from below in total internal reflection, steeper ones see out through Snell's window.
const SNELL_WINDOW_COS: f32 = 0.66;
// Share of the light from above that the surface passes downwards.
const UNDERSIDE_TRANSMISSION: f32 = 0.8;
// Camera altitudes, as fractions of the atmosphere height, over which the sky reflection turns
// from the camera's sky view LUT into the mean sky over the water.
const REFLECTION_LUT_BELOW: f32 = 0.02;
const REFLECTION_MEAN_ABOVE: f32 = 0.2;
// The wave pattern texture: texels per edge (`WAVE_PATTERN_SIZE` in water.rs), its sines, and
// the scale that fits its values into the snorm range.
const WAVE_PATTERN_SIZE: u32 = 64u;
const PATTERN_SINES: u32 = 16u;
const PATTERN_SCALE: f32 = 3.0;
// `WATER_TIME_PERIOD_S` and `RIVER_SPEED_RANGE_M_S` in the renderer.
const WATER_TIME_PERIOD_S: f32 = 1024.0;
const RIVER_SPEED_RANGE_M_S: f32 = 8.0;

// River surfaces (D57). Ripples are the larger layer of the sea's wave pattern this many times
// finer (a whole number, so the pattern keeps its period over the wave period), about 2 m. One
// layer: a second one put the lighting over a register cliff (see the header).
const RIVER_RIPPLE_SCALE: f32 = 4.0;
// Cycle of the flow advection: each of the two phases restarts once per cycle, half a cycle
// apart, so a ripple never moves more than speed times this before it fades out. Divides
// WATER_TIME_PERIOD_S, so the cycle wraps with the time without a jump.
const RIVER_FLOW_PERIOD_S: f32 = 2.0;
// The ripples' slope as a share of the sea's larger layer: still water, per metre per second of
// flow (capped at 4 m/s), and on fast white water.
const RIVER_SLOPE_STILL: f32 = 0.5;
const RIVER_SLOPE_PER_M_S: f32 = 0.35;
const RIVER_SLOPE_WHITEWATER: f32 = 1.6;
// Speeds over which a churning reach turns from smooth to white water, metres per second.
const RIVER_FOAM_SPEED_FROM: f32 = 0.6;
const RIVER_FOAM_SPEED_TO: f32 = 2.5;
// Depth over which the river surface thins out at the shore and over backwaters, metres.
const RIVER_EDGE_M: f32 = 0.25;
// A corridor that runs under the terrain no farther than this behind the terrain hit marks the
// terrain as a river bank, wet in a band of RIVER_WET_BAND_M over the river's level: narrower
// than the shore's, so the floodplain (filled to a freeboard of 0.25 m over the water) stays dry
// and the corridor's outer edge never shows as the edge of a wet stripe.
const RIVER_BANK_REACH_M: f32 = 30.0;
const RIVER_WET_BAND_M: f32 = 0.2;

// The cube sphere mapping of D21 (`crates/vx_worldgen/src/cubemap.rs`): the face of the largest
// absolute component (ties to x, then y), the gnomonic coordinates of the face's axes ((y, z) on
// the X faces, (z, x) on the Y faces, (x, y) on the Z faces) over the major component, the grid
// coordinate a = 5x / (4 + |x|). Returns the node coordinates (0 to `cells`) and the face of the
// direction of `p`. Mirrored on the CPU by `level_texel` in the tests of water.rs.
fn level_texel(p: vec3<f32>, cells: f32) -> vec3<f32> {
    let a = abs(p);
    var face = 0.0;
    var major = a.x;
    var minor = vec2<f32>(p.y, p.z);
    if a.x >= a.y && a.x >= a.z {
        face = select(0.0, 1.0, p.x < 0.0);
    } else if a.y >= a.z {
        face = select(2.0, 3.0, p.y < 0.0);
        major = a.y;
        minor = vec2<f32>(p.z, p.x);
    } else {
        face = select(4.0, 5.0, p.z < 0.0);
        major = a.z;
        minor = vec2<f32>(p.x, p.y);
    }
    let x = minor / max(major, 1.0e-30);
    let grid = 5.0 * x / (4.0 + abs(x));
    return vec3<f32>((grid + 1.0) * (0.5 * cells), face);
}

// Water at the direction of `p` (relative to the planet centre): x the level, NO_LEVEL without
// water, the bilinear blend of the four surrounding nodes renormalised over the nodes that hold
// water; y the depth allowance, their plain bilinear blend. A blend with the no water sentinel
// would dry a whole cell along every coast; renormalised, the level reaches one cell past the
// last wet node and the per pixel terrain test draws the shore, while the allowance (negative on
// dry nodes by their height above the water) stops it just past the shore instead of filling
// every hollow under the level in that cell (`PlanetAtlas::water_depth_layers`). Two gathers at
// the corner the four node texels share, so the hardware picks exactly them. Mirrored on the CPU
// by `water_at` in water.rs.
fn water_at(p: vec3<f32>) -> vec2<f32> {
    let cells = water.params.z;
    if cells < 1.0 {
        return vec2<f32>(NO_LEVEL, 0.0);
    }
    let t = level_texel(p, cells);
    let base = clamp(floor(t.xy), vec2<f32>(0.0), vec2<f32>(cells - 1.0));
    let f = clamp(t.xy - base, vec2<f32>(0.0), vec2<f32>(1.0));
    // Gather order: (i, j + 1), (i + 1, j + 1), (i + 1, j), (i, j).
    let uv = (base + 1.0) / (cells + 1.0);
    let levels = textureGather(0, level_map, level_sampler, uv, i32(t.z));
    let depths = textureGather(1, level_map, level_sampler, uv, i32(t.z));
    let weights = vec4<f32>((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));
    let wet = levels > vec4<f32>(NO_WATER_BELOW);
    let wet_weights = select(vec4<f32>(0.0), weights, wet);
    let total = dot(wet_weights, vec4<f32>(1.0));
    if total <= 0.0 {
        return vec2<f32>(NO_LEVEL, 0.0);
    }
    return vec2<f32>(dot(wet_weights, select(vec4<f32>(0.0), levels, wet)) / total, dot(weights, depths));
}

// Altitude above the mean radius of the point `t` along the unit ray with `b` = dot(camera,
// ray), from the camera's own: |c + t r|^2 - R^2 = h (2R + h) + t (2b + t).
fn altitude_along(t: f32, b: f32) -> f32 {
    let radius = bottom_radius();
    let h = water.camera.w;
    let excess = h * (2.0 * radius + h) + t * (2.0 * b + t);
    return excess / (sqrt(max(radius * radius + excess, 0.0)) + radius);
}

// Distance along the ray (`b` = dot(camera, ray)) to the sphere at `level` above the mean radius:
// the near root from outside (`entering`, -1 on a miss or when the sphere is behind the camera),
// the far root from inside. The constant term |c|^2 - (R + level)^2 comes from the altitudes and
// the roots from the stable pair q and c / q.
fn sphere_root(level: f32, b: f32, entering: bool) -> f32 {
    let dh = water.camera.w - level;
    let c = dh * (2.0 * (bottom_radius() + level) + dh);
    let disc = b * b - c;
    if disc < 0.0 {
        return -1.0;
    }
    let q = -(b + select(-1.0, 1.0, b >= 0.0) * sqrt(disc));
    if entering {
        if c < 0.0 || b >= 0.0 {
            return -1.0;
        }
        return c / q;
    }
    return select(c / q, q, b < 0.0);
}

// One layer of the wave pattern at `q` (relative to the wave origin): xyz the slope, w the
// height relative to the amplitude, faded out before the layer's waves alias (a few pixels per
// wave) and towards the far field.
fn wave_layer(layer: vec4<f32>, drift: vec4<f32>, q: vec3<f32>, footprint: f32, flat: f32) -> vec4<f32> {
    let fade = flat * (1.0 - smoothstep(0.12, 0.3, footprint * layer.z));
    if fade <= 0.0 {
        return vec4<f32>(0.0);
    }
    let u = fract(q * layer.x + drift.xyz * water.params.x);
    let s = textureSampleLevel(wave_pattern, wave_sampler, u, 0.0) * PATTERN_SCALE;
    return vec4<f32>(s.xyz * (layer.y * fade), s.w * fade);
}

// Share of the wave slope kept at grazing incidence. Near the horizon the waves of a low camera
// turn into streaks of sky and deep water; the stylised sea stays calm there, with enough left
// for a glint path under a low sun.
const GRAZING_CALM: f32 = 0.35;

// The wave normal's slope (xyz, body fixed) and crest height (w, about -1 to 1) at `q`: two
// layers of one periodic pattern at different scales drifting in different directions. Each
// layer's scale is a whole number of periods over the wave period and its drift a whole number
// of periods over the time period, so the pattern is the same wherever the render origin is and
// wraps with the time.
fn waves_at(q: vec3<f32>, distance: f32, cos_incidence: f32) -> vec4<f32> {
    let far_field = water.waves.z;
    let flat = 1.0 - smoothstep(0.3 * far_field, far_field, distance);
    if flat <= 0.0 {
        return vec4<f32>(0.0);
    }
    let footprint = distance * water.view.x / max(cos_incidence, 0.05);
    let w0 = wave_layer(water.wave_layers[0], water.wave_drift[0], q, footprint, flat);
    let w1 = wave_layer(water.wave_layers[1], water.wave_drift[1], q, footprint, flat);
    let calm = mix(GRAZING_CALM, 1.0, smoothstep(0.03, 0.4, cos_incidence));
    return vec4<f32>((w0.xyz + w1.xyz) * calm, 0.5 * (w0.w + w1.w));
}

// Light at a point of the water at radius `r` with unit up `up`, as the terms of
// `surface_radiance` in lighting.wgsl: the sun and the moon (D43) through the atmosphere on
// surfaces facing them (their visibility applied by the caller), and the sky irradiance on a
// horizontal surface with the moon's share by `second_light_weight`. Without a moon and at weight
// 0 the moon's terms are skipped.
struct SurfaceLight {
    sun: vec3<f32>,
    sky: vec3<f32>,
    // Zero without a moon in the sky.
    moon: vec3<f32>,
    // Unit direction towards the moon.
    moon_direction: vec3<f32>,
};

fn surface_light(r: f32, up: vec3<f32>) -> SurfaceLight {
    let e_sun = frame.sun_illuminance.rgb;
    let mu_sun = dot(up, frame.sun_direction.xyz);
    var light: SurfaceLight;
    light.sun = e_sun * transmittance_to_top(r, mu_sun) * planet_shadow(r, mu_sun);
    light.sky = sky_irradiance(r, mu_sun) * e_sun * frame.params.z;
    light.moon = vec3<f32>(0.0);
    light.moon_direction = up;
    if frame.moon.w > 0.0 {
        light.moon_direction = normalize(frame.moon.xyz);
        light.moon = moon_light(up * r, light.moon_direction);
    }
    let blend = second_light_weight();
    if blend > 0.0 {
        let second = atmosphere_frame.second_light.xyz;
        light.sky += sky_irradiance(r, dot(up, second)) * atmosphere_frame.second_illuminance.rgb * blend * frame.params.z;
    }
    return light;
}

// Radiance of a Lambert surface of `albedo` facing `n` under `light` at the point whose up is
// `up`: the direct sun and moon, the sky on the upper hemisphere of the normal and the night
// floor.
fn lambert(albedo: vec3<f32>, n: vec3<f32>, up: vec3<f32>, light: SurfaceLight) -> vec3<f32> {
    let hemisphere = 0.5 + 0.5 * dot(n, up);
    var irradiance = light.sun * max(dot(n, frame.sun_direction.xyz), 0.0) + light.sky * hemisphere;
    if frame.moon.w > 0.0 {
        irradiance += light.moon * max(dot(n, light.moon_direction), 0.0);
    }
    return albedo / PI * irradiance + albedo * atmosphere_frame.night_radiance.rgb * hemisphere;
}

// The sky view LUT along `dir` above the horizon, as `sky_view_radiance` in lighting.wgsl with the
// terms that depend only on the camera from the CPU.
fn sky_lut(dir: vec3<f32>) -> vec3<f32> {
    let up = water.sky_up.xyz;
    let view_zenith_cos = dot(dir, up);
    let side = dir - up * view_zenith_cos;
    let side_length = length(side);
    var light_view_cos = 1.0;
    if water.sky_sun.w > 0.5 && side_length > 1.0e-5 {
        light_view_cos = dot(water.sky_sun.xyz, side) / side_length;
    }
    let coord = acos(clamp(view_zenith_cos, -1.0, 1.0)) / water.sky_up.w;
    let v = 0.5 * (1.0 - sqrt(max(1.0 - coord, 0.0)));
    let u = sqrt(clamp(-light_view_cos * 0.5 + 0.5, 0.0, 1.0));
    let uv = vec2<f32>(sub_uv_from_unit(u, SKY_VIEW_SIZE.x), sub_uv_from_unit(clamp(v, 0.0, 1.0), SKY_VIEW_SIZE.y));
    return textureSampleLevel(sky_view_lut, lut_sampler, uv, 0.0).rgb;
}

// Fresnel reflectance over which the reflection turns from the mean sky into the sky view LUT:
// looking down into the water a few percent of the sky shows and its mean is enough; towards
// grazing angles the reflected horizon and sunset colours matter.
const REFLECTION_DETAIL_FROM: f32 = 0.04;
const REFLECTION_DETAIL_TO: f32 = 0.1;

// Sky radiance the water reflects along `dir` with the Fresnel reflectance `fresnel`, the mean
// sky radiance over the water (its irradiance over pi) or the sky view LUTs, the second light's
// by `second_light_weight` (D43). The LUTs hold the sky seen from the camera, which stands for
// the sky over the water while the camera is low; higher up the reflection stays the mean sky,
// so the sea seen from orbit does not reflect space.
fn sky_reflection(dir: vec3<f32>, light: SurfaceLight, fresnel: f32) -> vec3<f32> {
    let height = water.view.y;
    let low = 1.0 - smoothstep(REFLECTION_LUT_BELOW * height, REFLECTION_MEAN_ABOVE * height, water.camera.w);
    let detail = low * smoothstep(REFLECTION_DETAIL_FROM, REFLECTION_DETAIL_TO, fresnel);
    var radiance = light.sky / PI;
    if detail > 0.0 {
        var lut = sky_lut(dir) * frame.sun_illuminance.rgb;
        let blend = second_light_weight();
        if blend > 0.0 {
            let camera = lift_above_ground(frame.camera.xyz);
            let second = sky_view_lookup(sky_view_lut_second, camera, dir, atmosphere_frame.second_light.xyz, false);
            lut += second * atmosphere_frame.second_illuminance.rgb * blend;
        }
        radiance = mix(radiance, lut, detail);
    }
    return radiance + atmosphere_frame.night_radiance.rgb;
}

// Schlick's approximation of the Fresnel reflectance for the cosine `c`.
fn schlick(c: f32) -> f32 {
    let f0 = water.scattering.w;
    let m = 1.0 - clamp(c, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (1.0 - f0) * (m2 * m2 * m);
}

// The glint's lobe for a light from unit `l` at the cosine `n_l` with the wave normal `n`, seen
// from unit `v`: normalised Blinn-Phong with Schlick's Fresnel.
fn glint(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, n_l: f32) -> f32 {
    let half_vector = normalize(l + v);
    let shininess = water.waves.w;
    return schlick(dot(v, half_vector)) * (shininess + 8.0) / (8.0 * PI)
        * pow(max(dot(n, half_vector), 0.0), shininess) * n_l;
}

// What `under_water` finds: the radiance, and the share of `lit` in it.
struct UnderWater {
    radiance: vec3<f32>,
    through: vec3<f32>,
};

// The view from under the water at the camera's own direction over `lit`, the radiance the
// lighting computed for the pixel as if in air: the bottom, or the surface from below, through
// the water with the same absorption and no Fresnel. Inside Snell's window the surface shows what
// is above it, dimmed; outside it mirrors the water.
fn under_water(lit: vec3<f32>, ray: vec3<f32>, b: f32, t_ground: f32, camera_level: f32) -> UnderWater {
    let up = normalize(frame.camera.xyz);
    let light = surface_light(bottom_radius() + camera_level, up);
    // The sea's look at level 0, the lakes' above it.
    var absorption_shallow = water.absorption_shallow.rgb;
    var absorption_deep = water.absorption_deep.rgb;
    var scattering = water.scattering.rgb;
    if camera_level != 0.0 {
        let lake = lake_terms(up);
        absorption_shallow = lake.absorption_shallow;
        absorption_deep = lake.absorption_deep;
        scattering = lake.scattering;
    }
    // The water's own light at the camera's depth: the light over the surface, dimmed on the way
    // down.
    let below = max(camera_level - water.camera.w, 0.0);
    let body = lambert(scattering, up, up, light) * exp(-absorption_shallow * below);
    let t_exit = sphere_root(camera_level, b, false);
    var behind = lit;
    var shown = 1.0;
    var path = t_ground;
    if t_exit >= 0.0 && t_exit < t_ground {
        path = t_exit;
        let window = smoothstep(SNELL_WINDOW_COS - 0.04, SNELL_WINDOW_COS + 0.04, dot(ray, up));
        behind = mix(body, lit * UNDERSIDE_TRANSMISSION, window);
        shown = UNDERSIDE_TRANSMISSION * window;
    }
    let bottom = exp(-absorption_shallow * path);
    let own = vec3<f32>(1.0) - exp(-absorption_deep * path);
    var out: UnderWater;
    out.radiance = behind * bottom + body * own;
    out.through = bottom * shown;
    return out;
}

struct WaterHit {
    // Distance along the unit view ray to the water surface, FAR without water.
    t: f32,
    // Level of the surface above the mean radius in metres.
    level: f32,
    // `water_at` the terrain hit's direction where it was looked up (no sea in front, terrain
    // under the highest level plus the caller's band), else NO_LEVEL; the lighting's wet band
    // reads it.
    ground: vec2<f32>,
    // True where a river corridor is the surface (its own look, ripples and foam).
    river: bool,
    // The river attribute word at the pixel (`river_attr_tex`) where a river is the surface or
    // the terrain is a river bank, 0 elsewhere; decoded where it is used, which keeps the
    // lighting's registers few.
    attributes: u32,
};

// Share of the river water, or of a river bank's wet band, the far fade keeps; 1 without a river.
fn water_fade(hit: WaterHit) -> f32 {
    return select(1.0, f32(hit.attributes >> 28u) / 15.0, hit.attributes != 0u);
}

// Height of the wet band over `hit.ground.x`: RIVER_WET_BAND_M on a river bank, WET_BAND_M by
// the sea and the lakes.
fn wet_band_of(hit: WaterHit) -> f32 {
    return select(WET_BAND_M, RIVER_WET_BAND_M, hit.attributes != 0u);
}

// No water along the ray.
fn no_water() -> WaterHit {
    var hit: WaterHit;
    hit.t = FAR;
    hit.level = 0.0;
    hit.ground = vec2<f32>(NO_LEVEL, 0.0);
    hit.river = false;
    hit.attributes = 0u;
    return hit;
}

// The water surface along the unit view `ray` through pixel `coord`: first where the ray meets
// the sea level sphere before the terrain at a wet direction (the sea, its horizon over terrain
// beyond it, the planet where no terrain is drawn), then the level at the terrain hit's own
// direction (lakes above the sea), then a river corridor nearer than either, with what the river
// pass wrote for it. A corridor just behind the terrain makes the terrain a river bank: its level
// goes into `ground` (when no lake or sea level is there) for the wet band. `depth` is the
// terrain's reverse-Z depth (0 for none), `depth_scale` turns a depth into a distance, `b` =
// dot(camera, ray), and the terrain hit lies `t_ground` along the ray (FAR for none) at
// `h_ground` above the mean radius. The level at the terrain's direction is looked up for terrain
// under the highest level on the map plus `band` and kept in the result.
fn find_water(
    coord: vec2<i32>,
    ray: vec3<f32>,
    depth: f32,
    depth_scale: f32,
    b: f32,
    t_ground: f32,
    h_ground: f32,
    band: f32,
) -> WaterHit {
    let camera = frame.camera.xyz;
    let h_cam = water.camera.w;
    var hit = no_water();
    if water.params.y > 0.5 {
        if h_cam > 0.0 {
            let t_sea = sphere_root(0.0, b, true);
            if t_sea >= 0.0 && t_sea < t_ground {
                let w = water_at(camera + t_sea * ray);
                let l = w.x;
                // Beyond the depth allowance the terrain behind lies too far under the level for
                // this water to reach it (no terrain: the sea from far away).
                let reaches = depth <= 0.0 || l - h_ground <= w.y;
                if l > NO_WATER_BELOW && h_cam > l && reaches {
                    var t = t_sea;
                    if l != 0.0 {
                        t = sphere_root(l, b, true);
                    }
                    if t >= 0.0 && t <= t_ground {
                        hit.t = t;
                        hit.level = l;
                    }
                }
            }
        }
        if hit.t >= FAR && depth > 0.0 && h_ground < water.params.w + band {
            hit.ground = water_at(camera + t_ground * ray);
            let l = hit.ground.x;
            if l > NO_WATER_BELOW && h_ground < l && l - h_ground <= hit.ground.y && h_cam > l {
                let t = sphere_root(l, b, true);
                if t >= 0.0 {
                    hit.t = min(t, t_ground);
                    hit.level = l;
                }
            }
        }
    }
    if water.wave_origin.w > 0.5 {
        let river_depth = textureLoad(river_depth_tex, coord, 0);
        if river_depth > 0.0 {
            let t = depth_scale / river_depth;
            let h = altitude_along(t, b);
            if river_depth > depth {
                // The river pass culls corridors seen from beneath (their back faces), so a
                // corridor here is seen from above whatever its level against the camera's: a
                // reach upstream of a walker lies over the eye and is still water (M4.8 W).
                if t < hit.t {
                    hit.t = t;
                    hit.level = h;
                    hit.river = true;
                    hit.attributes = textureLoad(river_attr_tex, coord, 0).x;
                }
            } else if hit.t >= FAR && hit.ground.x <= NO_WATER_BELOW && t - t_ground < RIVER_BANK_REACH_M {
                hit.ground = vec2<f32>(h, 0.0);
                hit.attributes = textureLoad(river_attr_tex, coord, 0).x;
            }
        }
    }
    return hit;
}

// The absorption and scattering of the body of water `hit` lies on (D57): the palette entry of a
// river or a lake over the clear look of its kind, or the sea's (level 0).
struct BodyTerms {
    absorption_shallow: vec3<f32>,
    absorption_deep: vec3<f32>,
    scattering: vec3<f32>,
};

// Bits under the eighths of a metre of a wet lake node's depth allowance: the lake's palette entry
// in steps of 1/4096 m (`lake_look_depth` in water.rs).
const LOOK_STEPS: f32 = 512.0;

// The look of the lake at the direction of `p`: the palette entry of the heaviest wet node over
// the clear lake look.
fn lake_terms(p: vec3<f32>) -> BodyTerms {
    var code = 0u;
    let cells = water.params.z;
    if cells >= 1.0 {
        let t = level_texel(p, cells);
        let base = clamp(floor(t.xy), vec2<f32>(0.0), vec2<f32>(cells - 1.0));
        let f = clamp(t.xy - base, vec2<f32>(0.0), vec2<f32>(1.0));
        let uv = (base + 1.0) / (cells + 1.0);
        let levels = textureGather(0, level_map, level_sampler, uv, i32(t.z));
        let depths = textureGather(1, level_map, level_sampler, uv, i32(t.z));
        let weights = vec4<f32>((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));
        var heaviest = -1.0;
        for (var k = 0; k < 4; k++) {
            if levels[k] > NO_WATER_BELOW && weights[k] > heaviest {
                heaviest = weights[k];
                code = u32(round(fract(depths[k] * 8.0) * LOOK_STEPS)) & 255u;
            }
        }
    }
    let entry = water_palette[code];
    let keep = 1.0 - entry.absorption_shallow.w;
    var body: BodyTerms;
    body.absorption_shallow = water.lake_absorption_shallow.rgb * keep + entry.absorption_shallow.rgb;
    body.absorption_deep = water.lake_absorption_deep.rgb * keep + entry.absorption_deep.rgb;
    body.scattering = water.lake_scattering.rgb * keep + entry.scattering.rgb;
    return body;
}

fn body_of(hit: WaterHit, p: vec3<f32>) -> BodyTerms {
    var body: BodyTerms;
    if hit.river {
        let entry = water_palette[(hit.attributes >> 16u) & 255u];
        let keep = 1.0 - entry.absorption_shallow.w;
        body.absorption_shallow = water.river_absorption_shallow.rgb * keep + entry.absorption_shallow.rgb;
        body.absorption_deep = water.river_absorption_deep.rgb * keep + entry.absorption_deep.rgb;
        body.scattering = water.river_scattering.rgb * keep + entry.scattering.rgb;
    } else if hit.level != 0.0 {
        return lake_terms(p);
    } else {
        body.absorption_shallow = water.absorption_shallow.rgb;
        body.absorption_deep = water.absorption_deep.rgb;
        body.scattering = water.scattering.rgb;
    }
    return body;
}

// The ripples of a river at `q` (relative to the wave origin) moving with the surface `velocity`
// (tangential, metres per second), as `waves_at` returns them: the larger layer of the wave
// pattern RIVER_RIPPLE_SCALE times finer, without the sea's drift, advected along the flow in two
// phases half a cycle apart and crossfaded so neither is seen when it restarts (Vlachos 2010);
// the blend is renormalised so the slope's spread holds through the crossfade. Steeper with the
// speed and on white water.
fn river_waves(q: vec3<f32>, velocity: vec3<f32>, whitewater: f32, distance: f32, cos_incidence: f32) -> vec4<f32> {
    let far_field = water.waves.z;
    let flat = 1.0 - smoothstep(0.3 * far_field, far_field, distance);
    if flat <= 0.0 {
        return vec4<f32>(0.0);
    }
    let footprint = distance * water.view.x / max(cos_incidence, 0.05);
    let speed = length(velocity);
    let gain = RIVER_SLOPE_STILL + RIVER_SLOPE_PER_M_S * min(speed, 4.0)
        + RIVER_SLOPE_WHITEWATER * whitewater * smoothstep(RIVER_FOAM_SPEED_FROM, RIVER_FOAM_SPEED_TO, speed);
    let phase = fract(water.params.x * (WATER_TIME_PERIOD_S / RIVER_FLOW_PERIOD_S));
    let other = fract(phase + 0.5);
    let w = 1.0 - abs(2.0 * phase - 1.0);
    let norm = inverseSqrt(w * w + (1.0 - w) * (1.0 - w));
    let qa = q - velocity * (phase * RIVER_FLOW_PERIOD_S);
    let qb = q - velocity * (other * RIVER_FLOW_PERIOD_S);
    let ripples = river_layer(water.wave_layers[0], qa, qb, w * norm, (1.0 - w) * norm, footprint, flat);
    let calm = mix(GRAZING_CALM, 1.0, smoothstep(0.03, 0.4, cos_incidence));
    return vec4<f32>(ripples.xyz * (gain * calm), ripples.w);
}

// One layer of a river's ripples as `wave_layer` returns it: the pattern RIVER_RIPPLE_SCALE times
// finer at the two advected positions `qa` and `qb`, blended by `wa` and `wb`.
fn river_layer(layer: vec4<f32>, qa: vec3<f32>, qb: vec3<f32>, wa: f32, wb: f32, footprint: f32, flat: f32) -> vec4<f32> {
    let fade = flat * (1.0 - smoothstep(0.12, 0.3, footprint * layer.z * RIVER_RIPPLE_SCALE));
    if fade <= 0.0 {
        return vec4<f32>(0.0);
    }
    let k = layer.x * RIVER_RIPPLE_SCALE;
    let a = textureSampleLevel(wave_pattern, wave_sampler, fract(qa * k), 0.0);
    let b = textureSampleLevel(wave_pattern, wave_sampler, fract(qb * k), 0.0);
    let s = (a * wa + b * wb) * PATTERN_SCALE;
    return vec4<f32>(s.xyz * (layer.y * fade), s.w * fade);
}

// Foam on a river: only where a churning reach (`whitewater`, by its class) runs fast, denser
// where the bed is close under the surface, broken into patches by the advected crest height
// (`crest`, about -1 to 1). Calm water, backwaters and still shallows stay clear.
fn river_foam(speed: f32, whitewater: f32, depth_m: f32, crest: f32) -> f32 {
    let agitation = whitewater * smoothstep(RIVER_FOAM_SPEED_FROM, RIVER_FOAM_SPEED_TO, speed);
    if agitation <= 0.0 {
        return 0.0;
    }
    let shallow = 1.0 - smoothstep(0.15, 1.2, depth_m);
    let coverage = agitation * (0.35 + 0.65 * shallow);
    let height = 0.5 + 0.5 * clamp(crest, -1.0, 1.0);
    return smoothstep(1.0 - coverage, 1.3 - coverage, height) * min(4.0 * coverage, 1.0);
}

// BEGIN R3 (M4.8)
// The falling sheet of an escarpment fall (D52, D68): white water in streaks drawn out along the
// drop, moving down it: the ripple pattern stretched FALL_STRETCH times along the vertical, moved
// down at FALL_SPEED_M_S.
const FALL_STRETCH: f32 = 9.0;
const FALL_SPEED_M_S: f32 = 14.0;
// The stored speed (metres per second) over which a churning reach is a falling sheet, the
// least foam cover of the sheet and the depth its look is that of at least.
const FALL_SPEED_FROM: f32 = 6.0;
const FALL_FOAM_LEAST: f32 = 0.62;
const FALL_DEPTH_M: f32 = 0.6;

// The unit normal of the sheet at `coord`, towards the camera, w the share in 0 to 1 by which it
// is a falling sheet (0 on a level pool, 1 on a face steeper than about 60 degrees).
fn fall_sheet(coord: vec2<i32>, ray: vec3<f32>, centre: vec3<f32>, up: vec3<f32>, speed: f32, whitewater: f32) -> vec4<f32> {
    if whitewater < 0.9 || speed < FALL_SPEED_FROM {
        return vec4<f32>(up, 0.0);
    }
    let n = cross(river_step(coord, vec2<i32>(1, 0), centre), river_step(coord, vec2<i32>(0, 1), centre));
    let l = length(n);
    if l <= 1.0e-12 {
        return vec4<f32>(up, 0.0);
    }
    let s = n / l;
    let steep = 1.0 - smoothstep(0.45, 0.75, abs(dot(s, up)));
    return vec4<f32>(select(s, -s, dot(s, ray) > 0.0), steep);
}

// END R3

// Foam depth of a lake over the sea's: little surf.
const LAKE_FOAM: f32 = 0.35;

struct WaterShade {
    // Radiance the surface sends towards the camera before the atmosphere in front of it: the
    // reflected sky, the sun glint, the water's own colour and the foam.
    surface: vec3<f32>,
    // Factor on the radiance of the bottom behind the surface: the water path's absorption, the
    // Fresnel transmission and the foam's cover.
    through: vec3<f32>,
};

// The camera relative point of the river depth target at `coord`, w 0 where no corridor is drawn
// there or the pixel lies off the target.
fn river_point(coord: vec2<i32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(river_depth_tex));
    if any(coord < vec2<i32>(0)) || any(coord >= size) {
        return vec4<f32>(0.0);
    }
    let d = textureLoad(river_depth_tex, coord, 0);
    if d <= 0.0 {
        return vec4<f32>(0.0);
    }
    let uv = (vec2<f32>(coord) + 0.5) / frame.params.xy;
    return vec4<f32>(unproject(vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0), d), 1.0);
}

// The step from `centre` to the nearer of the corridor points one pixel to either side along
// `axis`, signed as the step to the positive side; zero where neither side holds a corridor.
fn river_step(coord: vec2<i32>, axis: vec2<i32>, centre: vec3<f32>) -> vec3<f32> {
    let a = river_point(coord + axis);
    let b = river_point(coord - axis);
    let da = select(FAR, length(a.xyz - centre), a.w > 0.0);
    let db = select(FAR, length(b.xyz - centre), b.w > 0.0);
    if min(da, db) >= FAR {
        return vec3<f32>(0.0);
    }
    return select(centre - b.xyz, a.xyz - centre, da <= db);
}

// Unit normal of the corridor surface at the pixel `coord` (camera relative point `centre`) from
// its neighbours in the river depth target, on the side of `up`; `up` where the neighbours do not
// span the surface. A reach is not level: seen up its slope from under its level (a walker looking
// upstream) the ray meets the surface from above although it rises against the radial up, and the
// depth, the Fresnel term and the waves need the surface's own normal (M4.8 W). The nearer
// neighbour on each axis keeps the normal off another corridor behind the silhouette.
fn river_surface_normal(coord: vec2<i32>, centre: vec3<f32>, up: vec3<f32>) -> vec3<f32> {
    let n = cross(river_step(coord, vec2<i32>(1, 0), centre), river_step(coord, vec2<i32>(0, 1), centre));
    let l = length(n);
    if l <= 1.0e-12 {
        return up;
    }
    let s = n / l;
    let facing = select(s, -s, dot(s, up) < 0.0);
    // A slope steeper than a waterfall's face is a fold at a silhouette, not the surface.
    return select(up, facing, dot(facing, up) > 0.2);
}

// Shades the surface `hit` along the unit view `ray` through the pixel `coord` over the terrain
// hit `t_ground` along it at `h_ground` above the mean radius (FAR for none). The surface
// receives the shadow light's visibility (D37, D42).
fn shade_water(coord: vec2<i32>, ray: vec3<f32>, hit: WaterHit, t_ground: f32, h_ground: f32) -> WaterShade {
    let p = frame.camera.xyz + hit.t * ray;
    let radial = normalize(p);
    // A river's surface follows its reach's slope; the sea and the lakes are level.
    var up = radial;
    if hit.river {
        up = river_surface_normal(coord, hit.t * ray, radial);
    }
    let sun = frame.sun_direction.xyz;

    // BEGIN R3 (M4.8)
    var fall = 0.0;
    if hit.river {
        let packed_speed = length(unpack4x8snorm(hit.attributes).xy);
        let sheet = fall_sheet(coord, ray, hit.t * ray, radial,
            packed_speed * packed_speed * RIVER_SPEED_RANGE_M_S,
            f32((hit.attributes >> 24u) & 15u) / 15.0);
        fall = sheet.w;
        // Foam scatters the light of the whole sky, so the sheet is lit between its own face and
        // the vertical.
        up = normalize(mix(up, normalize(sheet.xyz + 0.8 * radial), fall));
    }
    // END R3

    // The wave normal first, before the light terms are live. A river's velocity is stored along
    // the camera's tangent axes; here it is laid back onto the tangent plane at the surface.
    let q = water.wave_origin.xyz + hit.t * ray;
    let cos_incidence = abs(dot(ray, up));
    var speed = 0.0;
    var whitewater = 0.0;
    var wave: vec4<f32>;
    if hit.river {
        let s = unpack4x8snorm(hit.attributes).xy;
        let v = s * (length(s) * RIVER_SPEED_RANGE_M_S);
        var velocity = water.camera_east.xyz * v.x + water.camera_north.xyz * v.y;
        velocity -= up * dot(velocity, up);
        speed = length(velocity);
        whitewater = f32((hit.attributes >> 24u) & 15u) / 15.0;
        // BEGIN R3 (M4.8)
        // On a falling sheet the same ripples stretched along the drop and moving down it (one
        // pattern lookup for both, so the lighting keeps its registers).
        var q_flow = q;
        var v_flow = velocity;
        if fall > 0.5 {
            q_flow = q - radial * (dot(q, radial) * (1.0 - 1.0 / FALL_STRETCH));
            v_flow = radial * (-FALL_SPEED_M_S / FALL_STRETCH);
        }
        wave = river_waves(q_flow, v_flow, whitewater, hit.t, cos_incidence);
        // END R3
    } else {
        wave = waves_at(q, hit.t, cos_incidence);
    }
    let slope = wave.xyz - up * dot(wave.xyz, up);
    let n = normalize(up - slope);

    var light = surface_light(bottom_radius() + max(hit.level, ground_offset()), radial);
    // The shadow light's visibility, which both lights take, as on the terrain.
    let visibility = sun_visibility(hit.t * ray, up, hit.t);
    light.sun *= visibility;
    light.moon *= visibility;

    var path = DEEP_M;
    var depth_m = DEEP_M;
    if t_ground < FAR {
        path = max(t_ground - hit.t, 0.0);
        // Level water: the ground's depth under the level. A river: the path's depth under its
        // sloping surface, which the levels miss where the ray climbs the reach.
        depth_m = select(max(hit.level - h_ground, 0.0), path * cos_incidence, hit.river);
    }
    // BEGIN R3 (M4.8)
    depth_m = mix(depth_m, max(depth_m, FALL_DEPTH_M), fall);
    // END R3
    let v = -ray;
    let fresnel = schlick(dot(n, v));
    var reflected = reflect(ray, n);
    let rise = dot(reflected, radial);
    if rise < 0.01 {
        reflected = normalize(reflected + radial * (0.01 - rise));
    }
    var surface = fresnel * sky_reflection(reflected, light, fresnel);
    let sun_n = dot(n, sun);
    if sun_n > 0.0 {
        surface += light.sun * glint(n, v, sun, sun_n);
    }
    let moon_n = dot(n, light.moon_direction);
    if frame.moon.w > 0.0 && moon_n > 0.0 {
        surface += light.moon * glint(n, v, light.moon_direction, moon_n);
    }

    // The bottom fades with the shallow absorption while the water's own colour builds up with
    // the deep absorption, lit like a horizontal surface; both are the body's own (D57).
    let body = body_of(hit, radial);
    let bottom = exp(-body.absorption_shallow * path);
    let own = vec3<f32>(1.0) - exp(-body.absorption_deep * path);
    surface += (1.0 - fresnel) * lambert(body.scattering, radial, radial, light) * own;

    // Foam. The sea and the lakes: a solid line along the shore where the water is shallow, its
    // soft outer edge wandering a little with the waves, gone by the foam depth. Rivers: white
    // water where a churning reach runs fast, never a band along a calm bank.
    let foam_depth = water.foam.w * select(1.0, LAKE_FOAM, hit.level != 0.0);
    var foam = 0.0;
    if hit.river {
        foam = river_foam(speed, whitewater, depth_m, wave.w);
        // BEGIN R3 (M4.8)
        if fall > 0.0 {
            foam = mix(foam, mix(FALL_FOAM_LEAST, 1.0, smoothstep(-0.7, 0.5, wave.w)), fall);
        }
        // END R3
    } else if foam_depth > 0.0 && depth_m < 1.5 * foam_depth {
        foam = 1.0 - smoothstep(0.4, 0.85, depth_m / foam_depth + 0.12 * wave.w);
    }
    if foam > 0.0 {
        surface = mix(surface, lambert(water.foam.rgb, n, radial, light), foam);
    }

    var out: WaterShade;
    out.surface = surface;
    out.through = bottom * ((1.0 - fresnel) * (1.0 - foam));
    if hit.river {
        // A river thins out over its first decimetres of depth, so the bank and a backwater's
        // ground show through with a soft edge, and with the far fade.
        let keep = water_fade(hit) * smoothstep(0.0, RIVER_EDGE_M, depth_m);
        out.surface *= keep;
        out.through = mix(vec3<f32>(1.0), out.through, keep);
    }
    return out;
}

// One sine of the wave pattern: a whole number of cycles along each axis over the texture, so
// the texture tiles; directions on a Fibonacci half sphere, lengths of 3.5 to 6.5 cycles.
fn pattern_cycles(j: u32) -> vec3<f32> {
    let t = (f32(j) + 0.5) / f32(PATTERN_SINES);
    let z = 1.0 - t;
    let r = sqrt(max(1.0 - z * z, 0.0));
    let phi = f32(j) * 2.39996323;
    let length = mix(3.5, 6.5, fract(f32(j) * 0.618034));
    return round(vec3<f32>(r * cos(phi), r * sin(phi), z) * length);
}

// Writes the wave pattern texture once (and after a reload of this file): a sum of sines with
// equal slope amplitudes, xyz the gradient and w the height, both normalised to an rms of about
// one and divided by PATTERN_SCALE into the snorm range.
@compute @workgroup_size(4, 4, 4)
fn wave_pattern_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= vec3<u32>(WAVE_PATTERN_SIZE)) {
        return;
    }
    let u = (vec3<f32>(id) + 0.5) / f32(WAVE_PATTERN_SIZE);
    var gradient = vec3<f32>(0.0);
    var height = 0.0;
    var heights = 0.0;
    for (var j = 0u; j < PATTERN_SINES; j++) {
        let k = pattern_cycles(j);
        let amplitude = 1.0 / length(k);
        let phase = 2.0 * PI * (dot(k, u) + fract(f32(j) * 0.754877666));
        gradient += k * (amplitude * cos(phase));
        height += amplitude * sin(phase);
        heights += 0.5 * amplitude * amplitude;
    }
    let rms_slope = sqrt(0.5 * f32(PATTERN_SINES));
    let value = vec4<f32>(gradient / rms_slope, height / sqrt(heights)) / PATTERN_SCALE;
    textureStore(wave_pattern_out, id, clamp(value, vec4<f32>(-1.0), vec4<f32>(1.0)));
}
