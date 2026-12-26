// The local air in front of the scene (D60): the height fog of the valleys and the cloud layer. Part of the lighting
// module after `shadow_sample.wgsl` (`crates/vx_render/src/lighting.rs`); reads the frame's air from
// `atmosphere_frame` (group 0) and the light on it from `sky_sh` (`project_sky_sh`), so no pixel
// looks up a LUT for it.
//
// The fog's extinction falls off exponentially with the height above its bottom (after Quilez,
// "Better Fog", https://iquilezles.org/articles/fog/) and stays at its largest below it. The
// planet curves away under a long ray, so the density along one is a Gaussian, and one analytic
// integral serves every distance: terrain, water and sky read the same function and meet at the
// horizon without a seam.

// 4 / pi, of the bound on the complementary error function (Abramowitz and Stegun 7.1.13).
const FOUR_OVER_PI: f32 = 1.27323954;
// Distance that stands for infinity along a ray into the sky.
const FOG_SKY_M: f32 = 1.0e6;

// Height above the bottom of the fog `t` metres along a ray of zenith cosine `mu` from the camera.
fn fog_height(mu: f32, t: f32) -> f32 {
    return atmosphere_frame.fog.z + t * (mu + t * (1.0 - mu * mu) * 0.5 / length(frame.camera.xyz));
}

// The fog from `t` metres on along the ray to infinity on the side its density falls to, per unit
// density at the bottom (x), and the ray's slope there (y).
fn fog_tail(mu: f32, t: f32) -> vec2<f32> {
    let inv_radius = 1.0 / length(frame.camera.xyz);
    let inv_height = atmosphere_frame.fog.y;
    let bend = (1.0 - mu * mu) * inv_radius;
    let slope = mu + t * bend;
    let q = 0.5 * slope * inv_height;
    let density = exp(-max(fog_height(mu, t), 0.0) * inv_height);
    return vec2<f32>(density / (abs(q) + sqrt(q * q + FOUR_OVER_PI * 0.5 * bend * inv_height)), slope);
}

// Optical depth of the fog along unit `dir` to `distance`.
fn fog_depth(dir: vec3<f32>, distance: f32) -> f32 {
    let fog = atmosphere_frame.fog;
    if !WEATHER || fog.x <= 0.0 {
        return 0.0;
    }
    let mu = clamp(dot(dir, normalize(frame.camera.xyz)), -1.0, 1.0);
    // Near the camera the density is exponential between the two ends.
    let near = min(distance, fog.w);
    let a = max(fog.z, 0.0) * fog.y;
    let b = max(fog_height(mu, near), 0.0) * fog.y;
    let mean = select((exp(-a) - exp(-b)) / (b - a), exp(-a), abs(b - a) < 1.0e-3);
    var path = near * mean;
    if distance > near {
        // Beyond, the planet's curve counts.
        let from_near = fog_tail(mu, near);
        let from_end = fog_tail(mu, distance);
        if from_near.y < 0.0 && from_end.y > 0.0 {
            // The ray passes its lowest point: the whole Gaussian less both ends.
            let bend = (1.0 - mu * mu) / length(frame.camera.xyz);
            let lowest = max(fog.z - 0.5 * mu * mu / bend, 0.0);
            path += max(exp(-lowest * fog.y) * sqrt(2.0 * PI / (bend * fog.y)) - from_near.x - from_end.x, 0.0);
        } else {
            path += abs(from_near.x - from_end.x);
        }
    }
    return fog.x * path;
}

// Optical depth of the fog from height `h` above its bottom towards a light of zenith cosine `mu`
// (`fog_tail` for a point off the view ray; a light under the horizon counts as on it).
fn fog_towards_light(h: f32, mu: f32) -> f32 {
    let fog = atmosphere_frame.fog;
    let slope = max(mu, 0.0);
    let bend = (1.0 - slope * slope) / length(frame.camera.xyz);
    let q = 0.5 * slope * fog.y;
    return fog.x * exp(-max(h, 0.0) * fog.y) / (q + sqrt(q * q + FOUR_OVER_PI * 0.5 * bend * fog.y));
}

// Height of the point `p` (relative to the planet centre) above the bottom of the fog.
fn height_in_fog(p: vec3<f32>) -> f32 {
    return atmosphere_frame.fog.z + length(p) - length(frame.camera.xyz);
}

// Share of the sky above `p` (relative to the planet centre) the fog over it hides, whose own light
// replaces it in the ambient.
fn fog_veil(p: vec3<f32>) -> f32 {
    let fog = atmosphere_frame.fog;
    if !WEATHER || fog.x <= 0.0 {
        return 0.0;
    }
    return 1.0 - exp(-fog.x * exp(-max(height_in_fog(p), 0.0) * fog.y) / fog.y);
}

// Unit direction of the light the shadows and the fog follow: the sun, or the moon at night.
fn main_light() -> vec3<f32> {
    return select(frame.sun_direction.xyz, atmosphere_frame.second_light.xyz, sky_sh.fog_beam.w > 0.5);
}

// Irradiance on the horizontal deep in the fog: its even light and the light its forward lobe
// carries on, which `sun_visibility` takes off the direct light.
fn fog_irradiance() -> vec3<f32> {
    let mu = dot(main_light(), normalize(frame.camera.xyz));
    return PI * sky_sh.fog_light.rgb + sky_sh.fog_beam.rgb * max(mu, FOG_MIN_SLOPE) / FOG_FORWARD;
}

// Visibility of the shadow light at camera relative `p` on a surface of unit normal `n`, `distance`
// metres from the camera, behind the terrain, the ships and the fog but not the clouds, whose shadow the
// terrain takes from the half resolution lighting.
fn sun_visibility_under_clouds(p: vec3<f32>, n: vec3<f32>, distance: f32) -> f32 {
    var visibility = cascade_sun_visibility(p, n, distance);
    if visibility <= 0.0 {
        return 0.0;
    }
    // Beside the cascades, not in them: the ships' maps count without any cascade too (D85).
    if SHIPS {
        visibility *= ship_sun_visibility(p, n);
    }
    if WEATHER && atmosphere_frame.fog.x > 0.0 {
        let at = frame.camera.xyz + p;
        let mu = dot(main_light(), at) / length(at);
        visibility *= exp(-fog_towards_light(height_in_fog(at), mu));
    }
    return visibility;
}

// Visibility of the shadow light on the water of this pixel. `fs_main` sets it before it shades the
// water: the shadow, the fog and the clouds in the middle of that would take the whole pass from 80
// registers to 96 (RDNA 3), which slows every pixel by a tenth.
var<private> water_visibility: f32 = 1.0;

// The hook of the water for the visibility of the shadow light on it.
fn sun_visibility(p: vec3<f32>, n: vec3<f32>, distance: f32) -> f32 {
    return water_visibility;
}

// Radiance of the lit fog towards the camera along unit `dir`: the light scattered around in it and
// the forward lobe about the sun, or the moon when it lights the fog.
fn fog_radiance(dir: vec3<f32>) -> vec3<f32> {
    return sky_sh.fog_light.rgb + sky_sh.fog_beam.rgb * forward_lobe(dot(dir, main_light()));
}

// The Henyey-Greenstein phase function at `FORWARD_G`, per steradian.
const FORWARD_G: f32 = 0.75;
fn forward_lobe(cos_theta: f32) -> f32 {
    let d = 1.0 + FORWARD_G * FORWARD_G - 2.0 * FORWARD_G * cos_theta;
    return (1.0 - FORWARD_G * FORWARD_G) / (4.0 * PI * d * sqrt(d));
}

// `radiance` seen through the fog in front of `distance` along unit `dir`.
fn through_fog(radiance: vec3<f32>, dir: vec3<f32>, distance: f32) -> vec3<f32> {
    let depth = fog_depth(dir, distance);
    if depth <= 0.0 {
        return radiance;
    }
    return mix(fog_radiance(dir), radiance, exp(-depth));
}

// ---------------------------------------------------------------------------------------------
// The cloud layer (D60): a sphere at `atmosphere_frame.cloud.x` whose noise over a threshold is
// cloud. A flat layer, so its light is modelled from the noise as if it were the thickness.
// ---------------------------------------------------------------------------------------------

// The pattern of `crates/vx_render/src/clouds.rs`, a tiling volume.
@group(2) @binding(8) var cloud_pattern: texture_3d<f32>;
@group(2) @binding(9) var cloud_sampler: sampler;

// The octaves of the clouds, checked against clouds.rs by its tests.
const CLOUD_PERIODS: vec4<f32> = vec4<f32>(1.0, 7.0, 37.0, 151.0);
const CLOUD_WEIGHTS: vec4<f32> = vec4<f32>(0.32, 0.42, 0.18, 0.08);
const CLOUD_EDGE: f32 = 0.05;
const CLOUD_TEXELS: f32 = 64.0;
// The smallest and largest value the pattern takes.
const CLOUD_RANGE: vec2<f32> = vec2<f32>(0.06, 0.92);
// Noise over the threshold at which a cloud is as thick as they come.
const CLOUD_THICK: f32 = 0.16;
// How far towards the light the noise is compared for the relief of the clouds, in metres.
const CLOUD_RELIEF_M: f32 = 350.0;
// Distances over which the layer appears in front of the camera and over which it dissolves in
// front of the terrain that pierces it.
const CLOUD_NEAR_M: vec2<f32> = vec2<f32>(0.0, 200.0);
// Slope of a ray to the layer under which the layer dissolves, so its far rim meets the sky softly.
const CLOUD_RIM: f32 = 0.06;
const CLOUD_CONTACT_M: f32 = 400.0;

// The point `p` relative to the camera in the pattern, in base periods.
fn cloud_coordinates(p: vec3<f32>) -> vec3<f32> {
    let q = p * atmosphere_frame.cloud.w;
    let c = atmosphere_frame.cloud_wind.x;
    let s = atmosphere_frame.cloud_wind.y;
    return atmosphere_frame.cloud_origin.xyz + vec3<f32>(c * q.x - s * q.z, q.y, s * q.x + c * q.z);
}

// The two large octaves at `q` for a footprint of `2^lod` texels of the first.
fn cloud_shape(q: vec3<f32>, lod: f32) -> f32 {
    let l = vec2<f32>(lod) + log2(CLOUD_PERIODS.xy);
    return textureSampleLevel(cloud_pattern, cloud_sampler, q, max(l.x, 0.0)).x * CLOUD_WEIGHTS.x
        + textureSampleLevel(cloud_pattern, cloud_sampler, q * CLOUD_PERIODS.y, max(l.y, 0.0)).x * CLOUD_WEIGHTS.y;
}

// Whether no value of the small octaves makes a cloud where the large ones are `shape`.
fn cloudless(shape: f32) -> bool {
    return shape + (CLOUD_WEIGHTS.z + CLOUD_WEIGHTS.w) * CLOUD_RANGE.y <= atmosphere_frame.cloud.y;
}

// Whether the clouds are opaque whatever the small octaves are there.
fn clouded(shape: f32) -> bool {
    return shape + (CLOUD_WEIGHTS.z + CLOUD_WEIGHTS.w) * CLOUD_RANGE.x >= atmosphere_frame.cloud.y + CLOUD_EDGE;
}

// What the third octave adds to `cloud_shape` at `q`, with the smallest at its mean.
fn cloud_detail(q: vec3<f32>, lod: f32) -> f32 {
    let l = max(lod + log2(CLOUD_PERIODS.z), 0.0);
    return textureSampleLevel(cloud_pattern, cloud_sampler, q * CLOUD_PERIODS.z, l).x * CLOUD_WEIGHTS.z + 0.5 * CLOUD_WEIGHTS.w;
}

// Opacity of the clouds where the noise is `n`.
fn cloud_opacity(n: f32) -> f32 {
    return smoothstep(0.0, CLOUD_EDGE, n - atmosphere_frame.cloud.y);
}

// Share of the shadow light that passes the clouds over camera relative `p`.
fn through_clouds(p: vec3<f32>) -> f32 {
    let everywhere = atmosphere_frame.cloud_wind.w;
    let layer = atmosphere_frame.cloud;
    if layer.z <= 0.0 && everywhere <= 0.0 {
        return 1.0;
    }
    let at = frame.camera.xyz + p;
    let under = 1.0 - smoothstep(-DECK_HALF_M, DECK_HALF_M, length(at) - layer.x);
    if layer.z <= 0.0 || under <= 0.0 {
        return 1.0 - everywhere * under;
    }
    let light = main_light();
    let t = ray_sphere(at, light, layer.x).y;
    let q = cloud_coordinates(p + max(t, 0.0) * light);
    let shape = cloud_shape(q, 0.0);
    if cloudless(shape) {
        return 1.0;
    }
    var shade = 1.0;
    if !clouded(shape) {
        shade = cloud_opacity(shape + cloud_detail(q, 0.0));
    }
    return 1.0 - atmosphere_frame.cloud_origin.w * layer.z * under * shade;
}

// Radiance of the closed deck's underside at zenith cosine `c`, the light of the frame's lights.
fn deck_underside(c: f32) -> vec3<f32> {
    let e = DECK_TRANSMISSION * (sky_sh.cloud_light.rgb * sky_sh.cloud_light.w + sky_sh.cloud_sky.rgb);
    return deck_radiance(e, c);
}

// Distance along unit `dir` to the cloud layer, negative without one ahead.
fn distance_to_clouds(dir: vec3<f32>) -> f32 {
    let r = atmosphere_frame.cloud.x;
    let shell = ray_sphere(frame.camera.xyz, dir, r);
    return select(shell.y, shell.x, length(frame.camera.xyz) > r);
}

struct CloudHit {
    // Radiance towards the camera without the air in front.
    radiance: vec3<f32>,
    opacity: f32,
    distance: f32,
};

// The cloud layer along unit `dir` where it is nearer than `limit` metres, for a pixel of
// `pixel_rad`.
fn cloud_layer(dir: vec3<f32>, limit: f32, pixel_rad: f32) -> CloudHit {
    var out: CloudHit;
    out.radiance = vec3<f32>(0.0);
    out.opacity = 0.0;
    out.distance = 0.0;
    let layer = atmosphere_frame.cloud;
    if layer.z <= 0.0 {
        return out;
    }
    let camera = frame.camera.xyz;
    let t = distance_to_clouds(dir);
    if t <= 0.0 || t >= limit {
        return out;
    }
    out.distance = t;
    let q = cloud_coordinates(t * dir);
    let up = normalize(camera + t * dir);
    let c = dot(dir, up);
    // The footprint's mean width: the layer is seen at a slant.
    let footprint = pixel_rad * t / sqrt(max(abs(c), 0.02));
    let lod = log2(max(footprint * layer.w * CLOUD_TEXELS, 1.0e-6));
    let shape = cloud_shape(q, lod);
    if cloudless(shape) {
        return out;
    }
    var n = shape + cloud_detail(q, lod);
    let fine = lod + log2(CLOUD_PERIODS.w);
    n += CLOUD_WEIGHTS.w * (textureSampleLevel(cloud_pattern, cloud_sampler, q * CLOUD_PERIODS.w, max(fine, 0.0)).x - 0.5);
    let near = smoothstep(CLOUD_NEAR_M.x, CLOUD_NEAR_M.y, t);
    let rim = smoothstep(0.0, CLOUD_RIM, abs(c));
    out.opacity = cloud_opacity(n) * layer.z * near * rim;
    if out.opacity <= 0.0 {
        return out;
    }
    let thick = clamp((n - layer.y) / CLOUD_THICK, 0.0, 1.0);
    let light = main_light();
    let side = light - up * dot(light, up);
    let towards = cloud_shape(cloud_coordinates(t * dir + side * CLOUD_RELIEF_M), lod);
    let lit = clamp(0.5 + 5.0 * (shape - towards), 0.0, 1.0);

    let beam = sky_sh.cloud_light.rgb;
    let slope = sky_sh.cloud_light.w;
    let sky = sky_sh.cloud_sky.rgb;
    // From above: a white, faintly shaded surface.
    let top = (beam * slope * mix(0.45, 0.95, lit) + sky) * (0.8 / PI);
    // From below: the light through it, less the thicker it is, the lit sides, the glow of thin
    // edges about the light, and the light of the sky and the ground.
    let ground = atmosphere.ground.rgb * (beam * slope + sky);
    let through = mix(0.9, 0.24, thick) * mix(0.65, 1.2, lit);
    let glow = forward_lobe(dot(dir, light)) * exp(-5.0 * thick);
    let heap = (beam * (max(slope, 0.25) * through) + sky * 0.6 + ground * 0.5) / PI + beam * (0.35 * glow);
    let deck = deck_underside(c) * mix(1.35, 0.72, thick) * mix(0.9, 1.1, lit);
    let under = mix(heap, deck, atmosphere_frame.cloud_wind.z);
    out.radiance = mix(top, under, 1.0 - smoothstep(-DECK_HALF_M, DECK_HALF_M, length(camera) - layer.x));
    return out;
}

// How far the camera is inside a closed deck, 0 to 1, and the radiance around it there.
fn inside_deck() -> vec4<f32> {
    let overcast = atmosphere_frame.cloud_wind.z;
    if overcast <= 0.0 {
        return vec4<f32>(0.0);
    }
    let h = (length(frame.camera.xyz) - atmosphere_frame.cloud.x) / DECK_HALF_M;
    let around = (sky_sh.cloud_light.rgb * sky_sh.cloud_light.w + sky_sh.cloud_sky.rgb) * (0.5 / PI);
    return vec4<f32>(around, overcast * exp(-h * h));
}
