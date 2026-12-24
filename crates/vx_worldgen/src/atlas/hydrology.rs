//! What the atlas keeps of its hydrology (D51): the discharge accumulated down the receiver
//! graph, the drainage area, flow direction, slope, Strahler order, the height above the nearest
//! drainage (HAND, Nobre et al. 2011), the lake table and the water optics of D57 derived from
//! the catchment. Runs on the final surface, after the climate, on the graph vertices.
//!
//! Every loop runs in vertex index or stack order (rule 2). Logarithms and powers use the plain
//! arithmetic kernels below, never the platform's (D13).

use glam::DVec3;
use vx_core::PlanetParams;

use super::erosion::Network;
use super::graph::{NONE, SphereGraph};
use crate::hydro::{LakeRecord, LakeType, WaterMix};

/// Largest algae weight of a lake, warm and still: a green tinge over the blue. Tuning without a
/// source.
const LAKE_ALGAE: f64 = 0.3;
/// Largest tannin weight of a lake: amber shallows, not the black water of its small rivers, which
/// light and time bleach in a lake. Tuning without a source.
const LAKE_TANNIN: f64 = 0.3;
/// Height over the drainage added on a salt flat and the ground that drains straight to it, metres:
/// several times the riparian height, so the climate alone waters it. Tuning without a source.
const SALT_HAND_M: f32 = 60.0;

use super::climate::exp_neg;
use super::drainage::Surface;
use super::lakes;

/// Seconds in a Julian year: precipitation in metres per year becomes a flow in m^3/s.
pub(crate) const SECONDS_PER_YEAR: f64 = 31_557_600.0;

/// Natural logarithm of 2 and log10 of e.
const LN_2: f64 = std::f64::consts::LN_2;
const LOG10_E: f64 = std::f64::consts::LOG10_E;

/// `ln(x)` for a positive normal `x`: the exponent from the bits and an atanh series on the
/// mantissa folded into `[1/sqrt 2, sqrt 2)`. Absolute error under 1e-10. Zero for `x <= 0`.
pub(crate) fn ln_det(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 || x.is_infinite() {
        return 0.0;
    }
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let series = s
        * (2.0
            + s2 * (2.0 / 3.0
                + s2 * (2.0 / 5.0 + s2 * (2.0 / 7.0 + s2 * (2.0 / 9.0 + s2 * (2.0 / 11.0))))));
    e as f64 * LN_2 + series
}

/// `log10(x)` from [`ln_det`].
pub(crate) fn log10_det(x: f64) -> f64 {
    ln_det(x) * LOG10_E
}

/// `x^p` for `x >= 0` as `exp(p ln x)` from [`ln_det`] and [`exp_neg`]; 0 for `x <= 0`.
pub(crate) fn pow_det(x: f64, p: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        return 0.0;
    }
    let y = p * ln_det(x);
    if y < 0.0 {
        exp_neg(-y)
    } else {
        1.0 / exp_neg(y)
    }
}

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Accumulates `values` down the receiver graph: every land vertex adds its total to its
/// receiver, donors before receivers.
pub(crate) fn accumulate(net: &Network, mut values: Vec<f64>) -> Vec<f64> {
    for &v in net.stack.iter().rev() {
        let r = net.receiver[v as usize];
        if r != NONE {
            values[r as usize] += values[v as usize];
        }
    }
    values
}

/// The per vertex results of [`compute`].
pub(crate) struct Hydrology {
    /// `log10` of the drainage area in square metres, 0 on the sea.
    pub(crate) log_area: Vec<f32>,
    /// Unit tangent towards the receiver in the body fixed frame (zero on the sea and at an
    /// outlet), one array per axis.
    pub(crate) flow: [Vec<f32>; 3],
    /// Drop to the receiver over the distance, on the filled surface; 0 on the sea.
    pub(crate) slope: Vec<f32>,
    /// Height above the nearest drainage downstream in metres.
    pub(crate) hand: Vec<f32>,
    /// Strahler order on the network of vertices at or over the river threshold, 0 elsewhere.
    pub(crate) strahler: Vec<u8>,
    /// Discharge in m^3/s, 0 on the sea; at a lake's outlet before its own losses.
    pub(crate) discharge: Vec<f64>,
    /// Lake id per vertex, [`NONE`] off lakes.
    pub(crate) lake_id: Vec<u32>,
    /// One record per lake, in lake id order.
    pub(crate) lakes: Vec<LakeRecord>,
    /// Direction of each lake's outlet vertex, zero without one.
    pub(crate) lake_outlet_dirs: Vec<DVec3>,
    /// Water mix of each lake.
    pub(crate) lake_mix: Vec<WaterMix>,
    /// Water mix of a river at each vertex.
    pub(crate) vertex_mix: Vec<WaterMix>,
}

/// Inputs from the finished stages, per graph vertex.
pub(crate) struct Inputs<'a> {
    pub(crate) graph: &'a SphereGraph,
    pub(crate) surface: &'a Surface,
    /// Annual precipitation in metres.
    pub(crate) precipitation_m: &'a [f32],
    /// Annual mean temperature in degrees Celsius.
    pub(crate) temperature_c: &'a [f32],
    /// Drainage area at which a vertex is a river, in square metres.
    pub(crate) threshold_m2: f64,
    pub(crate) params: &'a PlanetParams,
}

fn weight_u8(w: f64) -> u8 {
    (w.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Computes the hydrology of the final surface.
pub(crate) fn compute(input: &Inputs<'_>) -> Hydrology {
    let Inputs {
        graph,
        surface,
        precipitation_m,
        temperature_c,
        threshold_m2,
        params,
    } = *input;
    let count = graph.len();
    let net = &surface.network;
    let relief = params.atlas.relief_m;

    let runoff: Vec<f64> = (0..count)
        .map(|v| {
            if surface.sea[v] {
                0.0
            } else {
                f64::from(precipitation_m[v]) * graph.area_m2[v] / SECONDS_PER_YEAR
            }
        })
        .collect();
    // The vertex each lake passes its water on from: the last of its vertices the stack reaches
    // from the sources, whose receiver lies outside it (the bottom of a lake without an outlet).
    // A lake may touch two ways out at its level; like `lakes::balance`, all its water takes the
    // one, so a lake has one outlet.
    let climate = lakes::Climate {
        precipitation_m,
        temperature_c,
        params,
    };
    let lake_count = surface.lakes.len();
    let mut lake_loss = vec![0.0f64; lake_count];
    for v in 0..count {
        if let Some(lake) = surface.lakes.get(surface.lake[v] as usize) {
            lake_loss[surface.lake[v] as usize] += climate.loss_m3_s(graph, v, lake.seepage_m);
        }
    }
    let mut exit = vec![NONE; lake_count];
    let mut lake_catchment = vec![0.0f64; lake_count];
    let mut held = vec![0.0f64; lake_count];
    for &v in net.stack.iter().rev() {
        let (l, r) = (surface.lake[v as usize], net.receiver[v as usize]);
        if l != NONE && (r == NONE || surface.lake[r as usize] != l) {
            exit[l as usize] = v;
        }
    }
    // The discharge: the rain accumulated down the receivers, less what each lake it passes
    // loses (D56).
    let discharge = {
        let mut q = runoff.clone();
        for &v in net.stack.iter().rev() {
            let v = v as usize;
            let (l, r) = (surface.lake[v], net.receiver[v]);
            let mut passed = q[v];
            if l != NONE && (r == NONE || surface.lake[r as usize] != l) {
                let l = l as usize;
                lake_catchment[l] += net.area_m2[v];
                if exit[l] != v as u32 {
                    held[l] += passed;
                    continue;
                }
                q[v] += held[l];
                passed = (q[v] - lake_loss[l]).max(0.0);
            }
            if r != NONE {
                q[r as usize] += passed;
            }
        }
        for (x, &sea) in q.iter_mut().zip(&surface.sea) {
            if sea {
                *x = 0.0;
            }
        }
        q
    };

    let log_area: Vec<f32> = (0..count)
        .map(|v| {
            if surface.sea[v] {
                0.0
            } else {
                log10_det(net.area_m2[v]) as f32
            }
        })
        .collect();

    let mut slope = vec![0.0f32; count];
    let mut flow: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0f32; count]);
    for v in 0..count {
        let r = net.receiver[v];
        if surface.sea[v] || r == NONE {
            continue;
        }
        let r = r as usize;
        let hr = if surface.sea[r] { 0.0 } else { surface.fill[r] };
        slope[v] = ((surface.fill[v] - hr) / net.receiver_distance_m[v]).max(0.0) as f32;
        let d = graph.dirs[v];
        let t = graph.dirs[r] - d;
        let t = t - d * t.dot(d);
        let len = t.length();
        if len > 1.0e-12 {
            let t = t / len;
            flow[0][v] = t.x as f32;
            flow[1][v] = t.y as f32;
            flow[2][v] = t.z as f32;
        }
    }

    let stream = |v: usize| !surface.sea[v] && net.area_m2[v] >= threshold_m2;
    let mut strahler = vec![0u8; count];
    {
        let mut top = vec![0u8; count];
        let mut ties = vec![0u8; count];
        for &v in net.stack.iter().rev() {
            let v = v as usize;
            if !stream(v) {
                continue;
            }
            let order = match (top[v], ties[v]) {
                (0, _) => 1,
                (m, t) if t >= 2 => m.saturating_add(1),
                (m, _) => m,
            };
            strahler[v] = order;
            let r = net.receiver[v];
            if r != NONE {
                let r = r as usize;
                if order > top[r] {
                    top[r] = order;
                    ties[r] = 1;
                } else if order == top[r] {
                    ties[r] = ties[r].saturating_add(1);
                }
            }
        }
    }

    let mut hand = vec![0.0f32; count];
    {
        let mut drain_level = vec![0.0f64; count];
        let mut salt = vec![false; count];
        for &v in &net.stack {
            let v = v as usize;
            let is_drain = surface.lake[v] != NONE || stream(v);
            let r = net.receiver[v];
            if is_drain || r == NONE {
                drain_level[v] = surface.fill[v];
            } else {
                let r = r as usize;
                drain_level[v] = if surface.sea[r] { 0.0 } else { drain_level[r] };
            }
            hand[v] = (surface.elevation[v] - drain_level[v]).max(0.0) as f32;
            // The ground water of a salt flat wets no plant: the flat and what drains straight
            // to it stand high over any water.
            let flat = |v: usize| {
                let l = surface.lake[v];
                l != NONE && surface.lakes[l as usize].kind == LakeType::Playa
            };
            salt[v] =
                flat(v) || !is_drain && r != NONE && !surface.sea[r as usize] && salt[r as usize];
            if salt[v] {
                hand[v] += SALT_HAND_M;
            }
        }
    }

    // Runoff weighted means over each catchment of the glacial and tannin attributes.
    let mut glacial_attr = vec![0.0f64; count];
    let mut tannin_attr = vec![0.0f64; count];
    for v in 0..count {
        if surface.sea[v] {
            continue;
        }
        let t = f64::from(temperature_c[v]);
        let cold = smoothstep(2.0, -4.0, t);
        let high = smoothstep(0.1, 0.3, surface.elevation[v] / relief);
        glacial_attr[v] = runoff[v] * cold * high;
        let wet = smoothstep(0.5, 1.2, f64::from(precipitation_m[v]));
        let cool = (1.0 - (t - 4.0).abs() / 7.0).max(0.0);
        tannin_attr[v] = runoff[v] * wet * cool;
    }
    let glacial_sum = accumulate(net, glacial_attr);
    let tannin_sum = accumulate(net, tannin_attr);
    let runoff_sum = accumulate(net, runoff);
    let share = |sum: &[f64], v: usize| {
        if runoff_sum[v] > 0.0 {
            sum[v] / runoff_sum[v]
        } else {
            0.0
        }
    };

    let sediment_of = |q: f64, slope: f64| {
        0.9 * smoothstep(20.0, 1500.0, q) * (1.0 - smoothstep(0.003, 0.03, f64::from(slope as f32)))
    };
    let vertex_mix: Vec<WaterMix> = (0..count)
        .map(|v| {
            if surface.sea[v] {
                return WaterMix::default();
            }
            let sediment = sediment_of(discharge[v], f64::from(slope[v]));
            let glacial = (2.0 * share(&glacial_sum, v)).min(1.0);
            let tannin = (1.5 * share(&tannin_sum, v)).min(1.0);
            let warm = smoothstep(12.0, 24.0, f64::from(temperature_c[v]));
            let still = 1.0 - smoothstep(0.0005, 0.004, f64::from(slope[v]));
            let algae = 0.5 * warm * still * (1.0 - sediment);
            WaterMix {
                sediment: weight_u8(sediment),
                glacial: weight_u8(glacial),
                tannin: weight_u8(tannin),
                algae: weight_u8(algae),
            }
        })
        .collect();

    // The lake table.
    let mut temp_sum = vec![0.0f64; lake_count];
    let mut members = vec![0u32; lake_count];
    #[allow(clippy::needless_range_loop)]
    for v in 0..count {
        let id = surface.lake[v];
        if id == NONE || surface.sea[v] {
            continue;
        }
        let l = id as usize;
        temp_sum[l] += f64::from(temperature_c[v]);
        members[l] += 1;
    }
    let mut first_node = vec![NONE; count];
    for (k, &v) in graph.face_vertex.iter().enumerate() {
        if first_node[v as usize] == NONE {
            first_node[v as usize] = k as u32;
        }
    }
    let mut lakes = Vec::with_capacity(lake_count);
    let mut lake_outlet_dirs = Vec::with_capacity(lake_count);
    let mut lake_mix = Vec::with_capacity(lake_count);
    for (l, lake) in surface.lakes.iter().enumerate() {
        let member = exit[l];
        let (inflow, catchment, outlet, dir, glacial, tannin, sediment_q) = if member == NONE {
            (0.0, lake.area_m2, NONE, DVec3::ZERO, 0.0, 0.0, 0.0)
        } else {
            let m = member as usize;
            let r = net.receiver[m];
            let (outlet, dir) = if r == NONE {
                (NONE, DVec3::ZERO)
            } else {
                (first_node[r as usize], graph.dirs[r as usize])
            };
            (
                discharge[m],
                lake_catchment[l],
                outlet,
                dir,
                (2.0 * share(&glacial_sum, m)).min(1.0),
                (1.5 * share(&tannin_sum, m)).min(1.0),
                discharge[m],
            )
        };
        let mean_t = temp_sum[l] / f64::from(members[l].max(1));
        // A lake traps most of the silt of its inflow.
        let sediment = 0.35 * sediment_of(sediment_q, 0.0);
        // Residence time of a lake taken as five metres deep, in days.
        let residence_days = if inflow > 0.0 {
            lake.area_m2 * 5.0 / inflow / 86_400.0
        } else {
            1.0e4
        };
        let algae = smoothstep(12.0, 24.0, mean_t) * smoothstep(5.0, 60.0, residence_days);
        lake_mix.push(WaterMix {
            sediment: weight_u8(sediment),
            glacial: weight_u8(glacial),
            tannin: weight_u8(LAKE_TANNIN * tannin),
            algae: weight_u8(LAKE_ALGAE * algae * (1.0 - sediment)),
        });
        lakes.push(LakeRecord {
            level_m: lake.level_m as f32,
            area_m2: lake.area_m2 as f32,
            outlet_vertex: outlet,
            inflow_m3_s: inflow as f32,
            catchment_m2: catchment as f32,
            kind: lake.kind,
        });
        lake_outlet_dirs.push(dir);
    }

    Hydrology {
        log_area,
        flow,
        slope,
        hand,
        strahler,
        discharge,
        lake_id: surface.lake.clone(),
        lakes,
        lake_outlet_dirs,
        lake_mix,
        vertex_mix,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln_and_pow_agree_with_the_exact_values_and_grow_monotonically() {
        let allow = |a: f64, b: f64, tol: f64| {
            assert!((a - b).abs() <= tol * b.abs().max(1.0), "{a} vs {b}")
        };
        for &x in &[
            1.0e-6, 0.3, 1.0, 1.0001, 1.4143, 1.5, 2.0, 10.0, 1234.5, 6.0e9, 1.0e16,
        ] {
            allow(ln_det(x), x.ln(), 1e-9);
            allow(log10_det(x), x.log10(), 1e-9);
            allow(pow_det(x, 0.4), x.powf(0.4), 1e-8);
            allow(pow_det(x, -0.44), x.powf(-0.44), 1e-8);
        }
        assert_eq!(pow_det(0.0, 0.4), 0.0);
        let mut last = 0.0;
        let mut x = 1.0e-3;
        while x < 1.0e7 {
            let y = pow_det(x, 0.4);
            assert!(y > last, "pow is not monotone at {x}");
            last = y;
            x *= 1.07;
        }
    }
}
