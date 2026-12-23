//! Shared pieces of the layered rock recipes (R1: [`super::canyon`], [`super::mesa`]): the wall
//! profile of a stack of strata, the rock column the walls are cut from, and a bit codec that
//! packs integers into the sixteen landmark values.
//!
//! # The wall profile
//!
//! Where flat lying strata of different hardness are cut back by erosion, every hard band stands
//! as a cliff and every soft band weathers back to a slope at the stable angle of its debris; a
//! soft band resting on a hard one retreats farther than the cliff below it and leaves a bench
//! (the Tonto Platform on the Tapeats Sandstone and the Esplanade on the Supai Group in the
//! Grand Canyon: "harder, erosion resistant rocks such as the Coconino Sandstone and the Redwall
//! Limestone have eroded into bold cliffs; softer layers melt into slopes like the Tonto
//! Platform (Bright Angel Shale) and the Esplanade (Hermit Shale)", National Park Service,
//! "Geologic Formations", <https://home.nps.gov/grca/learn/nature/geologicformations.htm>).
//! [`WallProfile`] is that rule as a function: the horizontal run a wall needs to climb from one
//! height to another through a column, cliffs at `cliff_slope`, soft bands at `soft_slope`, and
//! a bench share that makes the whole wall's mean slope what the recipe asks for.
//!
//! A cliff stands only to the height its rock mass can hold: for a vertical face of a material of
//! cohesion `c` and unit weight `gamma = rho g` the critical height is `4 c / gamma` (Culmann's
//! wedge, the textbook limit of a vertical cut), so the tallest unbroken cliff scales with `1 / g`
//! (D69). Taller hard stacks break into tiers with a ledge between them. Landscape scale rock
//! strength is far below that of intact samples (Schmidt and Montgomery 1995, "Limits to
//! relief", Science 270, 617 to 620), so the reference height is the order of the tallest single
//! cliffs of layered canyon country (the Redwall Limestone, 500 to 800 ft, a "large red cliff
//! forming unit", <https://web.uri.edu/geofieldtrip/?p=46>) rather than a lab value.
//!
//! # Heights and the column
//!
//! Heights `z` are metres above a datum plane in the landmark's frame, `datum0 + ge east + gn
//! north`. The rock column the recipe adds as a province ([`layered_column`]) has its datum on
//! the same plane (its dip and dip axis are the plane's gradient, no fold), so the band at height
//! `z` is the column's band at cycle depth `(-z) mod cycle` and the terrain pass colours the
//! benches with exactly the band that shaped them.

use glam::DVec3;

use crate::rock::{RockBand, RockColumn, RockFamily};

/// Hardness from which a band stands as a cliff (full cliff at [`HARD_FULL`]).
pub(crate) const HARD_FROM: f64 = 0.42;
/// Hardness of a full cliff former.
pub(crate) const HARD_FULL: f64 = 0.58;
/// Rise over run of a bench: nearly flat, so the profile stays a function of the run.
const BENCH_SLOPE: f64 = 0.04;
/// Run of the ledge between two tiers of a cliff taller than its rock can hold, as a share of
/// the tier height.
const LEDGE_SHARE: f64 = 0.15;
/// Thickest band the codec stores, metres.
pub(crate) const MAX_BAND_M: f64 = 256.0;
/// Hardness steps of the codec.
const HARDNESS_STEPS: f64 = 7.0;
/// Most bands a recipe keeps (the column's array size).
pub(crate) const MAX_BANDS: usize = crate::rock::MAX_ROCK_BANDS;

/// One band of a recipe's column: its thickness and hardness as the codec stores them, so the
/// term and the column the terrain pass colours agree exactly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Band {
    /// Thickness, whole metres (1 to [`MAX_BAND_M`]).
    pub(crate) thickness_m: f64,
    /// Hardness in sevenths.
    pub(crate) hardness: f64,
}

impl Band {
    /// The band of `thickness_m` and `hardness` rounded to what the codec stores.
    pub(crate) fn quantised(thickness_m: f64, hardness: f64) -> Self {
        Self {
            thickness_m: thickness_m.round().clamp(1.0, MAX_BAND_M),
            hardness: (hardness.clamp(0.0, 1.0) * HARDNESS_STEPS).round() / HARDNESS_STEPS,
        }
    }

    /// How much of a cliff former the band is, 0 (a slope) to 1 (a cliff).
    pub(crate) fn cliff_share(&self) -> f64 {
        ((self.hardness - HARD_FROM) / (HARD_FULL - HARD_FROM)).clamp(0.0, 1.0)
    }
}

/// Writes `bands` (count, then 8 bits of thickness and 3 of hardness each).
pub(crate) fn write_bands(w: &mut BitWriter, bands: &[Band]) {
    let n = bands.len().min(MAX_BANDS);
    w.push(n as u64, 3);
    for b in &bands[..n] {
        w.push((b.thickness_m as u64).clamp(1, 256) - 1, 8);
        w.push((b.hardness * HARDNESS_STEPS).round() as u64, 3);
    }
}

/// Reads what [`write_bands`] wrote.
pub(crate) fn read_bands(r: &mut BitReader) -> Vec<Band> {
    let n = (r.pull(3) as usize).min(MAX_BANDS);
    (0..n)
        .map(|_| {
            let t = r.pull(8) as f64 + 1.0;
            let h = r.pull(3) as f64 / HARDNESS_STEPS;
            Band {
                thickness_m: t,
                hardness: h,
            }
        })
        .collect()
}

/// Bits per landmark value: an `f32` holds every integer below `2^24` exactly.
const WORD_BITS: usize = 24;

/// Packs unsigned integers into the landmark values from a start index, 24 bits per value.
pub(crate) struct BitWriter {
    words: Vec<u32>,
    bit: usize,
    capacity_bits: usize,
}

impl BitWriter {
    /// A writer over `words` values.
    pub(crate) fn new(words: usize) -> Self {
        Self {
            words: vec![0; words],
            bit: 0,
            capacity_bits: words * WORD_BITS,
        }
    }

    /// Bits still free.
    pub(crate) fn free(&self) -> usize {
        self.capacity_bits - self.bit
    }

    /// Appends the low `bits` of `value`; dropped (and `false`) when it does not fit.
    pub(crate) fn push(&mut self, value: u64, bits: usize) -> bool {
        if bits > self.free() {
            return false;
        }
        for k in 0..bits {
            if (value >> k) & 1 == 1 {
                let b = self.bit + k;
                self.words[b / WORD_BITS] |= 1 << (b % WORD_BITS);
            }
        }
        self.bit += bits;
        true
    }

    /// Appends a signed value as `bits` bits of two's complement.
    pub(crate) fn push_signed(&mut self, value: i64, bits: usize) -> bool {
        self.push((value as u64) & ((1u64 << bits) - 1), bits)
    }

    /// The values to store from the start index.
    pub(crate) fn into_values(self) -> Vec<f32> {
        self.words.iter().map(|&w| w as f32).collect()
    }
}

/// Reads what a [`BitWriter`] packed; past the end it reads zeros.
pub(crate) struct BitReader {
    words: Vec<u32>,
    bit: usize,
}

impl BitReader {
    /// A reader over the stored values.
    pub(crate) fn new(values: &[f32]) -> Self {
        Self {
            words: values
                .iter()
                .map(|&v| (v.max(0.0) as u32) & ((1 << WORD_BITS) - 1))
                .collect(),
            bit: 0,
        }
    }

    /// The next `bits` bits as an unsigned value.
    pub(crate) fn pull(&mut self, bits: usize) -> u64 {
        let mut out = 0u64;
        for k in 0..bits {
            let b = self.bit + k;
            if let Some(w) = self.words.get(b / WORD_BITS)
                && (w >> (b % WORD_BITS)) & 1 == 1
            {
                out |= 1 << k;
            }
        }
        self.bit += bits;
        out
    }

    /// The next `bits` bits as a signed value.
    pub(crate) fn pull_signed(&mut self, bits: usize) -> i64 {
        let v = self.pull(bits);
        if bits > 0 && (v >> (bits - 1)) & 1 == 1 {
            v as i64 - (1i64 << bits)
        } else {
            v as i64
        }
    }
}

/// A value in `lo..=hi` stored in `bits` bits.
pub(crate) fn quantise(x: f64, lo: f64, hi: f64, bits: usize) -> u64 {
    let steps = ((1u64 << bits) - 1) as f64;
    (((x - lo) / (hi - lo)).clamp(0.0, 1.0) * steps).round() as u64
}

/// The value [`quantise`] stored.
pub(crate) fn dequantise(q: u64, lo: f64, hi: f64, bits: usize) -> f64 {
    let steps = ((1u64 << bits) - 1) as f64;
    lo + (hi - lo) * q as f64 / steps
}

/// How a column's bands stand in a wall.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WallStyle {
    /// Rise over run of a cliff.
    pub(crate) cliff_slope: f64,
    /// Rise over run of a soft band (the stable slope of its debris).
    pub(crate) soft_slope: f64,
    /// Tallest unbroken cliff, metres.
    pub(crate) cliff_limit_m: f64,
    /// Mean rise over run asked of a wall climbing `span_m`: benches widen until the wall is
    /// this gentle; a wall already gentler keeps no bench.
    pub(crate) mean_slope: f64,
    /// Height the mean slope is asked over, metres (a canyon's depth, a mesa's height).
    pub(crate) span_m: f64,
    /// Height the span starts at, metres above the datum (0 for a canyon, whose datum is its
    /// floor; minus the height for a mesa, whose datum is its top).
    pub(crate) span_from_m: f64,
}

/// The run a wall needs to climb through a column, as a monotone piecewise linear table of
/// `(height, run)` knots between two heights, with the wall's mean slope beyond them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WallProfile {
    z: Vec<f64>,
    run: Vec<f64>,
    beyond_slope: f64,
}

/// Height segments of the column going up from `z0` to `z1`: `(from, to, band index, whether
/// the segment starts at the band's bottom)`, the band at height `z` being the one at cycle
/// depth `(-z) mod cycle` (band 0 just below the datum).
fn segments(bands: &[Band], z0: f64, z1: f64, mut f: impl FnMut(f64, f64, usize, bool)) {
    let cycle: f64 = bands.iter().map(|b| b.thickness_m).sum();
    if bands.is_empty() || cycle <= 0.0 || z1 <= z0 {
        return;
    }
    let mut z = z0;
    let mut guard = 0;
    while z < z1 && guard < 100_000 {
        guard += 1;
        // Going up the cycle depth falls: the band below `z` holds depths (top, top + t].
        let mut x = (-z).rem_euclid(cycle);
        if x <= 1.0e-9 {
            x = cycle;
        }
        let mut top = 0.0;
        let mut k = bands.len() - 1;
        for (i, b) in bands.iter().enumerate() {
            if x <= top + b.thickness_m + 1.0e-9 {
                k = i;
                break;
            }
            top += b.thickness_m;
        }
        let up = (x - top).max(1.0e-6);
        let from_bottom = (up - bands[k].thickness_m).abs() < 1.0e-6;
        let to = (z + up).min(z1);
        f(z, to, k, from_bottom);
        z = to;
    }
}

/// The knots of a wall through `bands` from `z_lo` to `z_hi` with `bench` metres of bench run
/// per unit of bench weight.
fn knots(
    bands: &[Band],
    style: &WallStyle,
    z_lo: f64,
    z_hi: f64,
    bench: f64,
) -> (Vec<f64>, Vec<f64>) {
    let cliff = style.cliff_slope.max(0.5);
    let soft = style.soft_slope.clamp(0.05, cliff);
    let slope_of = |b: &Band| {
        let s = b.cliff_share();
        soft + (cliff - soft) * s * s * (3.0 - 2.0 * s)
    };
    let n = bands.len();
    // Bench weight of a band: a soft band on a harder one retreats behind the cliff below it.
    // Each repeat of the column weathers on its own (the beds of a formation vary in thickness
    // and cementation along a cycle), so the weight carries a skewed factor per cycle and band
    // and a few benches take most of the run, as the Tonto Platform and the Esplanade do in the
    // Grand Canyon, instead of every cycle repeating the same tiers.
    let cycle_m: f64 = bands.iter().map(|b| b.thickness_m).sum::<f64>().max(1.0);
    let salt = cycle_m.to_bits() ^ (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let weight = |k: usize, z: f64| {
        let below = bands[(k + 1) % n];
        let b = bands[k];
        let cycle = (z / cycle_m).floor() as i64;
        let u = hash_unit(salt ^ (cycle as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ (k as u64));
        (below.cliff_share() - b.cliff_share()).max(0.0)
            * b.thickness_m.sqrt()
            * (0.15 + 3.0 * u * u * u)
    };
    let limit = style.cliff_limit_m.max(1.0);
    let mut z = vec![z_lo];
    let mut run = vec![0.0];
    let mut r = 0.0;
    let mut cliff_height = 0.0;
    segments(bands, z_lo, z_hi, |a, b, k, from_bottom| {
        let band = bands[k];
        let mut zc = a;
        if band.cliff_share() < 0.5 {
            cliff_height = 0.0;
        }
        let bench_run = bench * weight(k, 0.5 * (a + b));
        if from_bottom && bench_run > 0.0 {
            // The bench climbs the band's lower part gently: its rise stays inside the band, so
            // every height keeps its band.
            let rise_full = (0.5 * band.thickness_m).min(bench_run * BENCH_SLOPE);
            let rise = rise_full.min(b - zc);
            r += bench_run * rise / rise_full.max(1.0e-9);
            zc += rise;
            z.push(zc);
            run.push(r);
        }
        let s = slope_of(&band);
        if band.cliff_share() >= 0.5 {
            while b - zc > 1.0e-9 {
                let room = limit - cliff_height;
                if room <= 1.0e-9 {
                    // A ledge between two tiers of a cliff taller than its rock holds.
                    let ledge = LEDGE_SHARE * limit;
                    let rise = (ledge * BENCH_SLOPE).min(b - zc);
                    r += ledge * rise / (ledge * BENCH_SLOPE);
                    zc += rise;
                    z.push(zc);
                    run.push(r);
                    cliff_height = 0.0;
                    continue;
                }
                let step = room.min(b - zc);
                zc += step;
                cliff_height += step;
                r += step / s;
                z.push(zc);
                run.push(r);
            }
        } else if b > zc {
            r += (b - zc) / s;
            z.push(b);
            run.push(r);
        }
    });
    (z, run)
}

impl WallProfile {
    /// The profile of `bands` from height `z_lo` to `z_hi` in `style`. The bench share is
    /// solved over `style.span_m` from `style.span_from_m`, so the same column and style give the same
    /// wall whatever range the table covers.
    pub(crate) fn new(bands: &[Band], style: &WallStyle, z_lo: f64, z_hi: f64) -> Self {
        let span = style.span_m.max(1.0);
        let wanted = span / style.mean_slope.max(0.01);
        let total = |bench: f64| {
            let from = style.span_from_m;
            let (_, run) = knots(bands, style, from, from + span, bench);
            run.last().copied().unwrap_or(0.0)
        };
        let mut bench = 0.0;
        if total(0.0) < wanted {
            let mut hi = 64.0;
            let mut grow = 0;
            while total(hi) < wanted && grow < 30 {
                hi *= 2.0;
                grow += 1;
            }
            let mut lo = 0.0;
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if total(mid) < wanted {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            bench = hi;
        }
        let (mut z, mut run) = knots(bands, style, z_lo.min(z_hi - 1.0), z_hi, bench);
        if z.len() < 2 {
            z = vec![z_lo, z_lo + 1.0];
            run = vec![0.0, 1.0 / style.mean_slope.max(0.01)];
        }
        let rise = z[z.len() - 1] - z[0];
        let total_run = run[run.len() - 1];
        let beyond_slope = if total_run > 0.0 {
            (rise / total_run).max(0.01)
        } else {
            style.mean_slope.max(0.01)
        };
        Self {
            z,
            run,
            beyond_slope,
        }
    }

    /// The run from the table's start to height `z` (extrapolated beyond its ends).
    pub(crate) fn run_at(&self, z: f64) -> f64 {
        let n = self.z.len();
        if z <= self.z[0] {
            return (z - self.z[0]) / self.beyond_slope;
        }
        if z >= self.z[n - 1] {
            return self.run[n - 1] + (z - self.z[n - 1]) / self.beyond_slope;
        }
        let k = self.z.partition_point(|&h| h <= z).clamp(1, n - 1);
        let (z0, z1) = (self.z[k - 1], self.z[k]);
        let t = if z1 > z0 { (z - z0) / (z1 - z0) } else { 1.0 };
        self.run[k - 1] + t * (self.run[k] - self.run[k - 1])
    }

    /// The height reached after run `r` from the table's start (the inverse of
    /// [`WallProfile::run_at`]).
    pub(crate) fn z_at_run(&self, r: f64) -> f64 {
        let n = self.run.len();
        if r <= 0.0 {
            return self.z[0] + r * self.beyond_slope;
        }
        if r >= self.run[n - 1] {
            return self.z[n - 1] + (r - self.run[n - 1]) * self.beyond_slope;
        }
        let k = self.run.partition_point(|&x| x <= r).clamp(1, n - 1);
        let (r0, r1) = (self.run[k - 1], self.run[k]);
        let t = if r1 > r0 { (r - r0) / (r1 - r0) } else { 1.0 };
        self.z[k - 1] + t * (self.z[k] - self.z[k - 1])
    }

    /// Rise over run of the wall at height `z`.
    pub(crate) fn slope_at(&self, z: f64) -> f64 {
        let run = self.run_at(z + 0.5) - self.run_at(z - 0.5);
        1.0 / run.max(1.0e-3)
    }

    /// The height a wall reaches that starts at height `z0` and runs `r` metres away from its
    /// foot (`r` under 0 gives `z0`).
    pub(crate) fn climb(&self, z0: f64, r: f64) -> f64 {
        if r <= 0.0 {
            return z0;
        }
        self.z_at_run(self.run_at(z0) + r)
    }
}

/// Slope from which dry ground keeps no soil, so the strata of a soft band lie bare.
const BARE_SLOPE: f64 = 0.35;
/// Slope from which no climate keeps soil.
const CLIFF_FACE_SLOPE: f64 = 0.9;
/// Dryness (1 less the moisture) from which slopes lie bare.
const BARE_DRYNESS: f64 = 0.45;

/// The material of a wall at height `z` over the datum: bare rock (which the terrain pass
/// colours by the band there) on every cliff, and in dry climates on the slopes of the soft bands
/// too; `None` leaves benches and wet slopes to the ground of the climate. `slope` is the
/// surface's, or 0 where the caller does not know it: then the profile's own.
pub(crate) fn wall_material(
    profile: &WallProfile,
    z: f64,
    slope: f64,
    dryness: f64,
) -> Option<vx_voxel::Material> {
    let slope = if slope > 0.0 {
        slope
    } else {
        profile.slope_at(z)
    };
    let bare = slope > CLIFF_FACE_SLOPE || (slope > BARE_SLOPE && dryness > BARE_DRYNESS);
    bare.then_some(vx_voxel::Material::ROCK)
}

/// The band at height `z` above the datum.
#[cfg(test)]
pub(crate) fn band_at(bands: &[Band], z: f64) -> Option<Band> {
    let mut out = None;
    segments(bands, z - 1.0e-3, z, |_, _, k, _| out = Some(bands[k]));
    out
}

/// The rock column of `bands` (thickness and hardness as stored) with the colours, families and
/// joints of `host`'s bands in the same order (`host_index[k]` names the host band of band `k`),
/// its datum on the plane `datum_m + ge east + gn north` of a landmark at unit direction `centre`
/// with east and north `frame`, on a planet of mean radius `radius_m`: the dip is the plane's
/// gradient, no fold.
pub(crate) fn layered_column(
    bands: &[Band],
    host: &RockColumn,
    host_index: &[usize],
    radius_m: f64,
    datum_m: f64,
    gradient: (f64, f64),
    frame: (DVec3, DVec3),
) -> RockColumn {
    let fallback = RockBand {
        thickness_m: 10.0,
        colour: RockFamily::Sandstone.colour().map(|c| c as f32),
        family: RockFamily::Sandstone,
        hardness: 0.6,
        joint_spacing_m: 6.0,
    };
    let out_bands: Vec<RockBand> = bands
        .iter()
        .zip(host_index)
        .map(|(b, &k)| {
            let h = host.bands.get(k).copied().unwrap_or(fallback);
            RockBand {
                thickness_m: b.thickness_m,
                hardness: b.hardness as f32,
                ..h
            }
        })
        .collect();
    let datum_radius_m = radius_m + datum_m;
    let (ge, gn) = gradient;
    let g = (ge * ge + gn * gn).sqrt();
    let (east, north) = frame;
    let dip_axis = if g > 1.0e-12 {
        (east * ge + north * gn) / g
    } else {
        east
    };
    RockColumn {
        bands: out_bands,
        datum_radius_m,
        // The column's tilt `dip * datum_radius * (dir . axis)` equals `ge east_m + gn north_m`
        // with `east_m = radius (dir . east)`.
        dip: g * radius_m / datum_radius_m,
        dip_axis,
        warp_m: 0.0,
        warp_wavelength_m: 1000.0,
        warp_axis: north,
        edge_m: host.edge_m,
    }
}

/// Rust of a wall relative to its luminance: the colour of iron oxide films, linear.
const RUST: [f32; 3] = [1.75, 0.86, 0.42];

/// The column with its bands stained by iron: in dry air water seeping from iron bearing beds
/// leaves a film of oxide on the walls below, more on some beds than on others, so a grey
/// limestone stands as a red cliff (the Redwall Limestone's "prominent, red-stained cliffs",
/// <https://en.wikipedia.org/wiki/Redwall_Limestone>). `dryness` is 1 less the moisture; the
/// share of rust per band is tuning, drawn from `seed`.
pub(crate) fn stained(mut column: RockColumn, dryness: f64, seed: u64) -> RockColumn {
    for (k, band) in column.bands.iter_mut().enumerate() {
        let u = hash_unit(seed ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        // The film builds up on a standing cliff; a crumbling slope sheds it with its debris.
        let share = if f64::from(band.hardness) > HARD_FROM {
            0.5 + 0.5 * u
        } else {
            0.05 + 0.5 * u
        };
        let w = (dryness.clamp(0.0, 1.0) * share) as f32;
        let c = band.colour;
        let light = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        // A film also darkens a pale bed.
        let target = RUST.map(|r| (r * light * (1.0 - 0.35 * light)).min(1.0));
        band.colour = std::array::from_fn(|i| c[i] + (target[i] - c[i]) * w);
    }
    column
}

/// Writes a form into the atlas elevation box filtered over the node spacing (4 x 4 samples
/// per node on the tangent plane), so the far levels hold the mean of walls, mesas and pillars
/// rather than a point sample of them. `term` is the recipe's height term.
pub(crate) fn write_box_filtered(
    grid: &mut super::ElevationGrid<'_>,
    lm: &super::Landmark,
    term: impl Fn(&super::TermPoint) -> f64,
) {
    const K: usize = 4;
    let spacing = grid.spacing_m();
    let (east, north) = lm.frame();
    let radius = grid.radius_m();
    for v in grid.nodes_within(lm.dir, lm.footprint_m) {
        let d = grid.dir(v);
        let ground = grid.ground_m(v);
        let mut sum = 0.0;
        for j in 0..K {
            for i in 0..K {
                let ox = ((i as f64 + 0.5) / K as f64 - 0.5) * spacing;
                let oy = ((j as f64 + 0.5) / K as f64 - 0.5) * spacing;
                let p = (d * radius + east * ox + north * oy).normalize();
                let at = lm.term_point(p, radius, ground);
                if at.distance_m < lm.footprint_m && p.dot(lm.dir) > 0.0 {
                    sum += term(&at);
                }
            }
        }
        grid.add_m(v, sum / (K * K) as f64);
    }
}

/// Uniform in `[0, 1)` from a hash.
pub(crate) fn hash_unit(h: u64) -> f64 {
    (crate::seed::splitmix64(h) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Polynomial smooth minimum of `a` and `b` with width `k`.
pub(crate) fn smooth_min(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// Smoothstep of `x` over `[0, 1]`.
pub(crate) fn smooth01(x: f64) -> f64 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layers() -> Vec<Band> {
        vec![
            Band::quantised(40.0, 0.6),  // a cliff former under the datum
            Band::quantised(30.0, 0.25), // shale
            Band::quantised(60.0, 0.85), // a thick hard band
            Band::quantised(20.0, 0.3),
        ]
    }

    fn style() -> WallStyle {
        WallStyle {
            cliff_slope: 6.0,
            soft_slope: 0.8,
            cliff_limit_m: 250.0,
            mean_slope: 0.3,
            span_m: 600.0,
            span_from_m: 0.0,
        }
    }

    /// Dry air rusts the bands by different amounts and wet air leaves them.
    #[test]
    fn dry_walls_rust_and_wet_ones_do_not() {
        let host = RockColumn::for_planet(1, 600_000.0);
        let redness = |c: &RockColumn| -> Vec<f32> {
            c.bands.iter().map(|b| b.colour[0] / b.colour[2]).collect()
        };
        assert_eq!(stained(host.clone(), 0.0, 7), host);
        let (before, after) = (redness(&host), redness(&stained(host.clone(), 0.9, 7)));
        assert!(before.iter().zip(&after).all(|(a, b)| b >= a));
        assert!(before.iter().zip(&after).any(|(a, b)| *b > 1.3 * a));
    }

    #[test]
    fn the_codec_round_trips() {
        let mut w = BitWriter::new(4);
        assert!(w.push(5, 3));
        assert!(w.push_signed(-77, 8));
        assert!(w.push(123_456, 20));
        write_bands(&mut w, &layers()[..3]);
        assert!(!w.push(0, 64));
        let values = w.into_values();
        let mut r = BitReader::new(&values);
        assert_eq!(r.pull(3), 5);
        assert_eq!(r.pull_signed(8), -77);
        assert_eq!(r.pull(20), 123_456);
        assert_eq!(read_bands(&mut r), layers()[..3].to_vec());
    }

    /// The profile climbs monotonically, its inverse is exact, hard bands rise steeper than
    /// soft ones, and the mean slope over the span is the one asked when benches can supply it.
    #[test]
    fn the_wall_steps_on_hard_bands_and_keeps_its_mean_slope() {
        let bands = layers();
        let p = WallProfile::new(&bands, &style(), 0.0, 900.0);
        let mut last = p.run_at(0.0);
        for k in 1..=900 {
            let z = f64::from(k);
            let r = p.run_at(z);
            assert!(r >= last - 1.0e-9, "{z}");
            assert!((p.z_at_run(r) - z).abs() < 1.0e-6, "{z}");
            last = r;
        }
        let mean = 600.0 / (p.run_at(600.0) - p.run_at(0.0));
        assert!((mean - 0.3).abs() < 0.02, "{mean}");
        // Local slope inside a hard and a soft band.
        let slope = |z: f64| 1.0 / (p.run_at(z + 0.5) - p.run_at(z - 0.5));
        let hard = (0..900)
            .find(|&z| band_at(&bands, f64::from(z) + 0.5).is_some_and(|b| b.hardness > 0.8));
        let soft = (0..900)
            .find(|&z| band_at(&bands, f64::from(z) + 0.5).is_some_and(|b| b.hardness < 0.3));
        let (h, s) = (hard.expect("a hard band"), soft.expect("a soft band"));
        assert!(slope(f64::from(h) + 5.0) > 3.0 * slope(f64::from(s) + 5.0));
    }

    /// The band the profile uses at a height is the band the column colours there.
    #[test]
    fn the_column_shows_the_band_the_profile_used() {
        let bands = layers();
        let host = RockColumn::for_planet(3, 600_000.0);
        let index: Vec<usize> = (0..bands.len()).map(|k| k % host.bands.len()).collect();
        let (east, north) = (DVec3::X, DVec3::Y);
        let col = layered_column(
            &bands,
            &host,
            &index,
            600_000.0,
            500.0,
            (0.002, -0.001),
            (east, north),
        );
        let up = DVec3::Z;
        for &(e, n, z) in &[
            (0.0, 0.0, 13.0),
            (2000.0, -500.0, 77.0),
            (-3000.0, 1500.0, -45.0),
        ] {
            let dir = (up * 600_000.0 + east * e + north * n).normalize();
            let east_m = 600_000.0 * dir.dot(east);
            let north_m = 600_000.0 * dir.dot(north);
            let datum = 500.0 + 0.002 * east_m - 0.001 * north_m;
            let height = datum + z;
            let depth_below_datum = col.datum_radius_m - (600_000.0 + height);
            let got = col.stratum_at(dir, depth_below_datum).expect("bands");
            let want = band_at(&bands, z).expect("bands");
            assert!(
                (f64::from(got.hardness) - want.hardness).abs() < 1.0e-6,
                "{e} {n} {z}"
            );
            assert_eq!(got.thickness_m, want.thickness_m, "{e} {n} {z}");
        }
    }

    #[test]
    fn a_cliff_taller_than_its_rock_holds_breaks_into_tiers() {
        let bands = vec![Band::quantised(200.0, 0.9), Band::quantised(5.0, 0.2)];
        let mut st = style();
        st.cliff_limit_m = 60.0;
        st.mean_slope = 10.0;
        let p = WallProfile::new(&bands, &st, 0.0, 200.0);
        let steep = WallProfile::new(
            &bands,
            &WallStyle {
                cliff_limit_m: 1000.0,
                ..st
            },
            0.0,
            200.0,
        );
        assert!(p.run_at(150.0) > steep.run_at(150.0) + 2.0 * LEDGE_SHARE * 60.0 - 1.0);
    }
}
