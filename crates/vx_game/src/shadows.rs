//! The sun's shadow cascades on the game side (D37): each frame the cascade fit of
//! `vx_core::shadow` from the camera, its height above the ground and the shadow light, turned
//! into the renderer's camera relative [`ShadowView`]; and the BENCH-SHADOW line with the shadow
//! passes' means and p95.
//!
//! The fit advances its cascade states only for frames the renderer drew: a frame the surface
//! skips encodes no pass, so its states are dropped and the next frame plans from the last drawn
//! one, and the renderer's far cascade swap stays in step with the fit.

use glam::DVec3;
use vx_core::LightingParams;
use vx_core::shadow::{CascadeInputs, CascadeState, MAX_CASCADES, fit_cascades};
use vx_render::{GpuTimings, Renderer, ShadowLight, ShadowMaps, ShadowView};

use crate::camera::FlyCamera;
use crate::sky::Sky;
use crate::world::World;

/// The sun casts the cascades while it stands above this elevation at the camera, in degrees;
/// below it the terrain is lit by the sky alone (D43 hands the cascades to the moon below -18).
pub const SUN_SHADOW_ELEVATION_DEG: f64 = -12.0;

/// The light the cascades follow this frame: the sun above [`SUN_SHADOW_ELEVATION_DEG`] at the
/// camera (body fixed `camera_m`), else none. The moon's turn (D43, workstream N) slots in here.
pub fn shadow_light(sky: &Sky, camera_m: DVec3) -> Option<(DVec3, ShadowLight)> {
    let sun = sky.sun_light();
    let direction = sky.snapshot().sun_direction.normalize_or_zero();
    let up = camera_m.normalize_or(DVec3::Y);
    let elevation_deg = direction.dot(up).clamp(-1.0, 1.0).asin().to_degrees();
    (direction != DVec3::ZERO && elevation_deg > SUN_SHADOW_ELEVATION_DEG).then_some((
        direction,
        ShadowLight {
            direction: direction.as_vec3(),
            illuminance: sun.illuminance,
        },
    ))
}

/// The shadow array's shape for `params`.
pub fn shadow_maps(params: &LightingParams) -> ShadowMaps {
    ShadowMaps {
        size: params.shadow_map_size,
        cascades: params.shadow_cascades,
        caster_reach_m: params.shadow_caster_reach_m as f32,
    }
}

/// The cascade states between frames and this frame's fit.
pub struct Shadows {
    enabled: bool,
    /// The states after the last frame the renderer drew.
    committed: [CascadeState; MAX_CASCADES],
    /// This frame's states, committed by [`Shadows::after_render`] when the frame was drawn.
    pending: Option<[CascadeState; MAX_CASCADES]>,
    /// Frames drawn with shadows, the fit's schedule clock.
    frame: u64,
}

impl Shadows {
    /// `enabled` false (`--no-shadows`) passes no shadows at all.
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            committed: [CascadeState::default(); MAX_CASCADES],
            pending: None,
            frame: 0,
        }
    }

    /// The frame's shadows for the camera over `world` under `sky`: sizes the renderer's array
    /// from the world's lighting parameters and fits the cascades. `None` with shadows off,
    /// before the world and the sky exist, with no shadow light or above the fade heights; the
    /// cascades are then forgotten, so they render whole the frame shadows return instead of
    /// being read with an old light direction (after a night, the previous dusk's).
    pub fn frame_view(
        &mut self,
        renderer: &mut Renderer,
        world: Option<&World>,
        sky: Option<&Sky>,
        camera: &FlyCamera,
    ) -> Option<ShadowView> {
        self.pending = None;
        let view = self.fit(renderer, world, sky, camera);
        if view.is_none() {
            self.committed = [CascadeState::default(); MAX_CASCADES];
        }
        view
    }

    fn fit(
        &mut self,
        renderer: &mut Renderer,
        world: Option<&World>,
        sky: Option<&Sky>,
        camera: &FlyCamera,
    ) -> Option<ShadowView> {
        let (world, sky) = (world?, sky?);
        if !self.enabled {
            return None;
        }
        let params = world.config().lighting;
        renderer.set_shadow_maps(shadow_maps(&params));
        let camera_m = camera.position.m;
        let (direction, light) = shadow_light(sky, camera_m)?;
        let projection = camera.projection;
        let inputs = CascadeInputs {
            camera_m,
            forward: camera.forward(),
            tan_half_fov_y: f64::from(projection.fov_y_rad * 0.5).tan(),
            aspect: f64::from(projection.aspect),
            light_direction: direction,
            // The height over the generated surface beneath the camera: the eye height on foot,
            // the clearance in flight. Edits are ignored; they move it by a few metres where
            // the split factors act only above about 13 m.
            height_above_ground_m: world.altitude_m(camera_m).max(0.0),
            frame: self.frame,
        };
        let mut states = self.committed;
        let plan = fit_cascades(&inputs, &params, &mut states);
        let view = ShadowView::from_fit(light, &plan, &states, camera_m)?;
        self.pending = Some(states);
        Some(view)
    }

    /// Commits this frame's fit when the renderer drew the frame (`presented`), drops it when
    /// the surface skipped it.
    pub fn after_render(&mut self, presented: bool) {
        if let Some(states) = self.pending.take()
            && presented
        {
            self.committed = states;
            self.frame += 1;
        }
    }
}

/// Fresh GPU timings of the measured frames, for the BENCH-SHADOW line.
#[derive(Default)]
pub struct ShadowBench {
    last: Option<Vec<(&'static str, f64)>>,
    shadow_ms: Vec<f64>,
    per_cascade_ms: [Vec<f64>; MAX_CASCADES],
    cull_ms: Vec<f64>,
    terrain_ms: Vec<f64>,
    lighting_ms: Vec<f64>,
    total_ms: Vec<f64>,
}

impl ShadowBench {
    /// Records `timings` once per readback; a readback served again is skipped.
    pub fn record(&mut self, timings: &GpuTimings) {
        if self.last.as_ref() == Some(&timings.passes) {
            return;
        }
        self.last = Some(timings.passes.clone());
        self.shadow_ms.push(timings.shadow_ms());
        for (i, name) in GpuTimings::SHADOW_PASSES[..MAX_CASCADES].iter().enumerate() {
            // A cascade that did not render this frame counts as 0 in its mean.
            self.per_cascade_ms[i].push(timings.pass_ms(name).unwrap_or(0.0));
        }
        self.cull_ms
            .push(timings.pass_ms("cull").unwrap_or(f64::NAN));
        self.terrain_ms
            .push(timings.pass_ms("terrain").unwrap_or(f64::NAN));
        self.lighting_ms
            .push(timings.pass_ms("lighting").unwrap_or(f64::NAN));
        self.total_ms.push(timings.total_ms());
    }

    /// The BENCH-SHADOW line: readbacks, then per series the mean, the p95 and the max in ms.
    pub fn report(&self) -> String {
        let mut line = format!("BENCH-SHADOW readbacks={}", self.shadow_ms.len());
        let mut series = |name: &str, values: &[f64]| {
            let (mean, p95, max) = stats(values);
            line.push_str(&format!(
                " {name}_ms_mean={mean:.3} {name}_ms_p95={p95:.3} {name}_ms_max={max:.3}"
            ));
        };
        series("shadow", &self.shadow_ms);
        for (i, values) in self.per_cascade_ms.iter().enumerate() {
            series(&format!("shadow{i}"), values);
        }
        series("cull", &self.cull_ms);
        series("terrain", &self.terrain_ms);
        series("lighting", &self.lighting_ms);
        series("gpu", &self.total_ms);
        line
    }
}

/// Mean, p95 and max of the finite values, NaN for none.
fn stats(values: &[f64]) -> (f64, f64, f64) {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    v.sort_by(f64::total_cmp);
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let p95 = v[((v.len() - 1) as f64 * 0.95).round() as usize];
    (mean, p95, v[v.len() - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_stats_take_the_mean_p95_and_max() {
        let values: Vec<f64> = (1..=100).map(f64::from).collect();
        let (mean, p95, max) = stats(&values);
        assert!((mean - 50.5).abs() < 1.0e-9);
        assert_eq!(p95, 95.0);
        assert_eq!(max, 100.0);
        assert!(stats(&[f64::NAN]).0.is_nan());
    }
}
