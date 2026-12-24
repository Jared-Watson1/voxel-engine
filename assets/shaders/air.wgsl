// The local air in front of the scene (D60): the height fog of the valleys. Part of the lighting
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
    if fog.x <= 0.0 {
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
    if fog.x <= 0.0 {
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
// metres from the camera, behind the terrain and the fog: the hook of the lighting and the water.
fn sun_visibility(p: vec3<f32>, n: vec3<f32>, distance: f32) -> f32 {
    var visibility = cascade_sun_visibility(p, n, distance);
    if atmosphere_frame.fog.x > 0.0 {
        let at = frame.camera.xyz + p;
        let mu = dot(main_light(), at) / length(at);
        visibility *= exp(-fog_towards_light(height_in_fog(at), mu));
    }
    return visibility;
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
